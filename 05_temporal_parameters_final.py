import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


# ==================================================
# PATHS
# ==================================================

BASE = r"C:\Users\vicky\Gait_Analysis_Project"

GAIT_FILE = os.path.join(
    BASE,
    "output",
    "csv files",
    "gait_data.csv"
)

EVENT_FILE = os.path.join(
    BASE,
    "output",
    "csv files",
    "gait_events.csv"
)

OUTPUT = os.path.join(
    BASE,
    "output",
    "figures",
    "chapter-2"
)

os.makedirs(
    OUTPUT,
    exist_ok=True
)


# ==================================================
# VIDEO INFORMATION
# ==================================================

FPS = 29.97


# ==================================================
# LOAD DATA
# ==================================================

gait = pd.read_csv(GAIT_FILE)

events = pd.read_csv(EVENT_FILE)


print("==============================")
print("TEMPORAL GAIT ANALYSIS")
print("==============================")


# ==================================================
# HEEL STRIKE EVENTS
# ==================================================

left_hs = events[
    events["event"] == "Left Heel Strike"
].copy()


right_hs = events[
    events["event"] == "Right Heel Strike"
].copy()



# ==================================================
# STRIDE DURATION
# Same foot heel strike to next heel strike
# ==================================================

def stride_time(event_data):

    frames = event_data["frame"].values

    durations = []

    for i in range(len(frames)-1):

        diff = frames[i+1] - frames[i]

        time = diff / FPS

        # remove unrealistic values
        if 0.4 < time < 3:

            durations.append(time)

    return durations



left_stride = stride_time(left_hs)

right_stride = stride_time(right_hs)


all_stride = (
    left_stride +
    right_stride
)



# ==================================================
# STEP DURATION
# Alternating heel strikes
# ==================================================

all_hs = events[
    events["event"].isin(
        [
            "Left Heel Strike",
            "Right Heel Strike"
        ]
    )
].sort_values("frame")


step_frames = np.diff(
    all_hs["frame"].values
)


step_time = (
    step_frames /
    FPS
)


step_time = [
    x for x in step_time
    if 0.2 < x < 2
]



# ==================================================
# CADENCE
# ==================================================

total_steps = len(step_time)


walking_time = (
    gait["time"].iloc[-1]
    -
    gait["time"].iloc[0]
)


cadence = (
    total_steps /
    walking_time *
    60
)


# safety filter

if cadence > 200:

    cadence = np.nan



# ==================================================
# VARIABILITY
# ==================================================

stride_mean = np.mean(all_stride)

stride_std = np.std(all_stride)


stride_cv = (
    stride_std /
    stride_mean *
    100
)



# ==================================================
# SYMMETRY INDEX
# ==================================================

left_mean = np.mean(left_stride)

right_mean = np.mean(right_stride)


symmetry_index = (
    abs(left_mean-right_mean)
    /
    ((left_mean+right_mean)/2)
    *
    100
)



# ==================================================
# STANCE AND SWING ESTIMATION
# Based on ankle vertical movement
# NOT fixed 60/40 assumption
# ==================================================

ankle_y = (
    gait["left_ankle_y"]
    +
    gait["right_ankle_y"]
) / 2


# detect maximum foot lift point

toe_off_ratio = (
    np.percentile(
        ankle_y,
        35
    )
)


stance_percent = []

swing_percent = []


for value in ankle_y:

    if value > toe_off_ratio:

        stance_percent.append(1)

    else:

        swing_percent.append(1)



total = (
    len(stance_percent)
    +
    len(swing_percent)
)


stance = (
    len(stance_percent)
    /
    total
    *
    100
)


swing = (
    len(swing_percent)
    /
    total
    *
    100
)



# ==================================================
# RESULTS
# ==================================================

results = pd.DataFrame({

    "Average Stride Duration (s)":
    [np.mean(all_stride)],


    "Average Step Duration (s)":
    [np.mean(step_time)],


    "Cadence (steps/min)":
    [cadence],


    "Right Stride Duration (s)":
    [np.mean(right_stride)],


    "Left Stride Duration (s)":
    [np.mean(left_stride)],


    "Stance (%)":
    [stance],


    "Swing (%)":
    [swing],


    "Stride Variability CV (%)":
    [stride_cv],


    "Symmetry Index (%)":
    [symmetry_index]

})


print(results)



results.to_csv(
    os.path.join(
        OUTPUT,
        "temporal_gait_parameters_final.csv"
    ),
    index=False
)



# ==================================================
# PLOTS
# ==================================================

plots = [

(
all_stride,
"Stride Duration (s)",
"Fig1_Average_Stride_Duration.png"
),


(
step_time,
"Step Duration (s)",
"Fig2_Average_Step_Duration.png"
),


(
[cadence],
"Cadence (steps/min)",
"Fig3_Cadence.png"
),


(
right_stride,
"Right Stride Duration (s)",
"Fig4_Right_Stride_Duration.png"
),


(
left_stride,
"Left Stride Duration (s)",
"Fig5_Left_Stride_Duration.png"
),


(
[stance],
"Stance (%)",
"Fig6_Stance_Time.png"
),


(
[swing],
"Swing (%)",
"Fig7_Swing_Time.png"
),


(
[stride_cv],
"Stride Variability CV (%)",
"Fig8_Stride_Variability_CV.png"
),


(
[symmetry_index],
"Symmetry Index (%)",
"Fig9_Symmetry_Index.png"
)

]



for data,title,name in plots:


    plt.figure(
        figsize=(8,5)
    )


    plt.plot(
        data,
        marker="o"
    )


    plt.xlabel(
        "Gait Cycle"
    )


    plt.ylabel(
        title
    )


    plt.title(
        title
    )


    plt.grid()


    plt.tight_layout()


    plt.savefig(
        os.path.join(
            OUTPUT,
            name
        ),
        dpi=300
    )


    plt.close()



print()
print("==============================")
print("TEMPORAL PARAMETERS COMPLETE")
print("==============================")

print(
"Saved:",
OUTPUT
)