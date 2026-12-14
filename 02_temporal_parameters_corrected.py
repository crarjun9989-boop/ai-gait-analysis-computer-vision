# ============================================================
# 02_temporal_parameters_corrected.py
#
# Corrected Xsens-style Temporal Gait Parameters
#
# Input:
#   output/csv files/gait_data.csv
#   output/csv files/gait_events.csv
#
# Output:
#   output/csv files/temporal_parameters_corrected.csv
#   output/reports/temporal_summary.csv
#
# ============================================================

import os
import pandas as pd
import numpy as np


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

BASE = r"C:\Users\vicky\Gait_Analysis_Project"

DATA_PATH = os.path.join(
    BASE,
    "output",
    "csv files"
)

REPORT_PATH = os.path.join(
    BASE,
    "output",
    "reports"
)


os.makedirs(REPORT_PATH, exist_ok=True)


GAIT_FILE = os.path.join(
    DATA_PATH,
    "gait_data.csv"
)

EVENT_FILE = os.path.join(
    DATA_PATH,
    "gait_events.csv"
)


# ------------------------------------------------------------
# VIDEO INFORMATION
# ------------------------------------------------------------

FPS = 29.93

print("="*60)
print("TEMPORAL GAIT ANALYSIS")
print("="*60)


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

print("\nLoading gait data...")

gait = pd.read_csv(GAIT_FILE)

events = pd.read_csv(EVENT_FILE)


print("Gait rows :", len(gait))
print("Events    :", len(events))


# ------------------------------------------------------------
# CHECK COLUMNS
# ------------------------------------------------------------

print("\nGait columns:")
print(gait.columns.tolist())

print("\nEvent columns:")
print(events.columns.tolist())


# ------------------------------------------------------------
# CLEAN EVENTS
# ------------------------------------------------------------

events = events.dropna()


# keep heel strikes only

heel_events = events[
    events.astype(str)
    .apply(
        lambda x:
        x.str.contains(
            "heel",
            case=False
        ).any(),
        axis=1
    )
]


print("\nHeel strike events:")
print(len(heel_events))


# ------------------------------------------------------------
# SORT EVENTS
# ------------------------------------------------------------

frame_column = None

for col in events.columns:

    if "frame" in col.lower():

        frame_column = col
        break


if frame_column is None:

    raise Exception(
        "Frame column not found in gait_events.csv"
    )


heel_events = heel_events.sort_values(
    frame_column
)


heel_frames = (
    heel_events[frame_column]
    .astype(int)
    .values
)


# ------------------------------------------------------------
# CREATE STRIDE CYCLES
#
# Same foot heel strike to next same foot heel strike
# ------------------------------------------------------------

print("\nCreating stride cycles...")


cycles = []


left = heel_events[
    heel_events.astype(str)
    .apply(
        lambda x:
        x.str.contains(
            "Left",
            case=False
        ).any(),
        axis=1
    )
]


right = heel_events[
    heel_events.astype(str)
    .apply(
        lambda x:
        x.str.contains(
            "Right",
            case=False
        ).any(),
        axis=1
    )
]


left_frames = (
    left[frame_column]
    .astype(int)
    .values
)


right_frames = (
    right[frame_column]
    .astype(int)
    .values
)


# Left stride cycles

for i in range(len(left_frames)-1):

    start = left_frames[i]
    end = left_frames[i+1]

    cycles.append(
        [
            i+1,
            "Left",
            start,
            end
        ]
    )


# Right stride cycles

for i in range(len(right_frames)-1):

    start = right_frames[i]
    end = right_frames[i+1]

    cycles.append(
        [
            i+1,
            "Right",
            start,
            end
        ]
    )


cycles = pd.DataFrame(
    cycles,
    columns=[
        "Cycle",
        "Foot",
        "Start_Frame",
        "End_Frame"
    ]
)


print(
    "\nStride cycles created:",
    len(cycles)
)


# ------------------------------------------------------------
# CALCULATE STRIDE TIME
# ------------------------------------------------------------

cycles["Stride_Time_s"] = (
    cycles["End_Frame"]
    -
    cycles["Start_Frame"]
) / FPS


# remove unrealistic strides

cycles = cycles[
    (cycles["Stride_Time_s"] > 0.3)
    &
    (cycles["Stride_Time_s"] < 3.0)
]


print(
    "Valid cycles:",
    len(cycles)
)


print(
    cycles.head()
)
# ============================================================
# PART B
# Calculate remaining temporal gait parameters
# ============================================================


print("\nCalculating temporal parameters...")


# ------------------------------------------------------------
# STEP DURATION
#
# Step duration = opposite foot heel strike difference
# ------------------------------------------------------------

all_steps = []


left_hs = np.array(sorted(left_frames))

right_hs = np.array(sorted(right_frames))


for lf in left_hs:

    next_right = right_hs[
        right_hs > lf
    ]

    if len(next_right) > 0:

        rf = next_right[0]

        step_time = (
            rf - lf
        ) / FPS

        all_steps.append(
            [
                "Left_to_Right",
                lf,
                rf,
                step_time
            ]
        )



for rf in right_hs:

    next_left = left_hs[
        left_hs > rf
    ]

    if len(next_left) > 0:

        lf = next_left[0]

        step_time = (
            lf - rf
        ) / FPS

        all_steps.append(
            [
                "Right_to_Left",
                rf,
                lf,
                step_time
            ]
        )



steps = pd.DataFrame(
    all_steps,
    columns=[
        "Step_Type",
        "Start_Frame",
        "End_Frame",
        "Step_Time_s"
    ]
)


# remove unrealistic steps

steps = steps[
    (steps["Step_Time_s"] > 0.2)
    &
    (steps["Step_Time_s"] < 2)
]


print(
    "Valid steps:",
    len(steps)
)



# ------------------------------------------------------------
# CADENCE
#
# Correct formula:
#
# steps per minute =
# number of steps / walking time * 60
# ------------------------------------------------------------


walking_time = (
    gait["frame"].max()
    -
    gait["frame"].min()
) / FPS



total_steps = len(steps)



cadence = (
    total_steps
    /
    walking_time
    *
    60
)

# safety filtering

if cadence > 200:

    print(
        "Warning: unrealistic cadence detected"
    )

    cadence = np.nan



# ------------------------------------------------------------
# STANCE / SWING ESTIMATION
#
# No fixed 60/40 assumption
#
# Estimate toe-off using ankle velocity
# ------------------------------------------------------------


print(
    "\nEstimating gait phases..."
)


def estimate_swing(frame_start, frame_end, foot):


    if foot == "Left":

        y = gait[
            "left_ankle_y"
        ]

    else:

        y = gait[
            "right_ankle_y"
        ]


    segment = y[
        (gait["frame"] >= frame_start)
        &
        (gait["frame"] <= frame_end)
    ]


    if len(segment) < 5:

        return np.nan


    velocity = np.abs(
        np.diff(segment.values)
    )


    threshold = np.percentile(
        velocity,
        70
    )


    swing_frames = np.sum(
        velocity > threshold
    )


    total_frames = len(segment)


    swing_percentage = (
        swing_frames
        /
        total_frames
    ) * 100


    return swing_percentage



cycles["Swing_%"] = cycles.apply(
    lambda row:
    estimate_swing(
        row["Start_Frame"],
        row["End_Frame"],
        row["Foot"]
    ),
    axis=1
)


cycles["Stance_%"] = (
    100
    -
    cycles["Swing_%"]
)



cycles["Swing_Time_s"] = (
    cycles["Stride_Time_s"]
    *
    cycles["Swing_%"]
    /
    100
)



cycles["Stance_Time_s"] = (
    cycles["Stride_Time_s"]
    *
    cycles["Stance_%"]
    /
    100
)



# ------------------------------------------------------------
# STRIDE VARIABILITY
# ------------------------------------------------------------


stride_mean = (
    cycles["Stride_Time_s"]
    .mean()
)


stride_std = (
    cycles["Stride_Time_s"]
    .std()
)


stride_cv = (
    stride_std
    /
    stride_mean
) * 100



# ------------------------------------------------------------
# SYMMETRY INDEX
#
# Left-right stride comparison
# ------------------------------------------------------------


left_mean = cycles[
    cycles["Foot"]=="Left"
]["Stride_Time_s"].mean()



right_mean = cycles[
    cycles["Foot"]=="Right"
]["Stride_Time_s"].mean()



symmetry_index = (
    abs(
        left_mean-right_mean
    )
    /
    (
        0.5 *
        (
            left_mean
            +
            right_mean
        )
    )
) * 100



print("\nSummary")
print("-------------------------")

print(
    "Average stride:",
    round(stride_mean,3),
    "seconds"
)

print(
    "Average step:",
    round(
        steps["Step_Time_s"].mean(),
        3
    ),
    "seconds"
)

print(
    "Cadence:",
    round(cadence,2),
    "steps/min"
)

print(
    "Stride CV:",
    round(stride_cv,2),
    "%"
)

print(
    "Symmetry Index:",
    round(symmetry_index,2),
    "%"
)

# ============================================================
# PART C
# Save temporal results and create Chapter-2 figures
# ============================================================

import matplotlib.pyplot as plt


# ------------------------------------------------------------
# OUTPUT PATHS
# ------------------------------------------------------------

CSV_OUTPUT = os.path.join(
    BASE,
    "output",
    "csv files"
)

FIG_OUTPUT = os.path.join(
    BASE,
    "output",
    "figures",
    "chapter-2"
)


os.makedirs(
    CSV_OUTPUT,
    exist_ok=True
)

os.makedirs(
    FIG_OUTPUT,
    exist_ok=True
)



# ------------------------------------------------------------
# SAVE CYCLE DATA
# ------------------------------------------------------------

temporal_output = os.path.join(
    CSV_OUTPUT,
    "temporal_parameters_corrected.csv"
)


cycles.to_csv(
    temporal_output,
    index=False
)


print(
    "\nSaved:",
    temporal_output
)



# ------------------------------------------------------------
# CREATE SUMMARY TABLE
# ------------------------------------------------------------

summary = pd.DataFrame({

    "Parameter":[

        "Average Stride Duration (s)",
        "Average Step Duration (s)",
        "Cadence (steps/min)",
        "Right Stride Duration (s)",
        "Left Stride Duration (s)",
        "Average Stance Time (s)",
        "Average Swing Time (s)",
        "Stride Variability CV (%)",
        "Symmetry Index (%)"

    ],


    "Value":[

        cycles["Stride_Time_s"].mean(),

        steps["Step_Time_s"].mean(),

        cadence,

        cycles[
            cycles["Foot"]=="Right"
        ]["Stride_Time_s"].mean(),

        cycles[
            cycles["Foot"]=="Left"
        ]["Stride_Time_s"].mean(),

        cycles["Stance_Time_s"].mean(),

        cycles["Swing_Time_s"].mean(),

        stride_cv,

        symmetry_index

    ]

})


summary_file = os.path.join(
    REPORT_PATH,
    "temporal_summary.csv"
)


summary.to_csv(
    summary_file,
    index=False
)


print(
    "Saved:",
    summary_file
)



# ------------------------------------------------------------
# PLOT FUNCTION
# ------------------------------------------------------------


def create_plot(
    data,
    title,
    ylabel,
    filename
):

    plt.figure(
        figsize=(8,4)
    )


    plt.plot(
        data,
        marker="o"
    )


    plt.title(title)

    plt.xlabel(
        "Gait Cycle"
    )

    plt.ylabel(
        ylabel
    )


    plt.grid(
        True
    )


    plt.tight_layout()


    save_path = os.path.join(
        FIG_OUTPUT,
        filename
    )


    plt.savefig(
        save_path,
        dpi=300
    )


    plt.close()


    print(
        "Created:",
        filename
    )



# ------------------------------------------------------------
# 1. Average Stride Duration
# ------------------------------------------------------------

create_plot(
    cycles["Stride_Time_s"],
    "Average Stride Duration",
    "Time (s)",
    "Fig1_Average_Stride_Duration.png"
)



# ------------------------------------------------------------
# 2. Step Duration
# ------------------------------------------------------------

create_plot(
    steps["Step_Time_s"],
    "Average Step Duration",
    "Time (s)",
    "Fig2_Average_Step_Duration.png"
)



# ------------------------------------------------------------
# 3. Cadence
# ------------------------------------------------------------

create_plot(
    [cadence],
    "Cadence",
    "Steps/min",
    "Fig3_Cadence.png"
)



# ------------------------------------------------------------
# 4. Right stride duration
# ------------------------------------------------------------

create_plot(
    cycles[
        cycles["Foot"]=="Right"
    ]["Stride_Time_s"],

    "Right Stride Duration",

    "Time (s)",

    "Fig4_Right_Stride_Duration.png"
)



# ------------------------------------------------------------
# 5. Left stride duration
# ------------------------------------------------------------

create_plot(
    cycles[
        cycles["Foot"]=="Left"
    ]["Stride_Time_s"],

    "Left Stride Duration",

    "Time (s)",

    "Fig5_Left_Stride_Duration.png"
)



# ------------------------------------------------------------
# 6. Stance time
# ------------------------------------------------------------

create_plot(

    cycles["Stance_Time_s"],

    "Stance Time",

    "Time (s)",

    "Fig6_Stance_Time.png"

)



# ------------------------------------------------------------
# 7. Swing time
# ------------------------------------------------------------

create_plot(

    cycles["Swing_Time_s"],

    "Swing Time",

    "Time (s)",

    "Fig7_Swing_Time.png"

)



# ------------------------------------------------------------
# 8. Stride variability CV
# ------------------------------------------------------------

create_plot(

    cycles["Stride_Time_s"]
    .rolling(10)
    .std(),

    "Stride Time Variability",

    "Standard Deviation (s)",

    "Fig8_Stride_Variability_CV.png"

)



# ------------------------------------------------------------
# 9. Symmetry Index
# ------------------------------------------------------------

create_plot(

    [symmetry_index],

    "Gait Symmetry Index",

    "Symmetry (%)",

    "Fig9_Symmetry_Index.png"

)



print("\n")
print("="*60)
print("TEMPORAL GAIT ANALYSIS COMPLETED")
print("="*60)

print(
    "Figures saved in:"
)

print(
    FIG_OUTPUT
)

print(
    "CSV saved in:"
)

print(
    CSV_OUTPUT
)