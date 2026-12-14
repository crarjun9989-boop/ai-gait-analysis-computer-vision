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


FPS = 29.97



# ==================================================
# LOAD DATA
# ==================================================

gait = pd.read_csv(GAIT_FILE)

events = pd.read_csv(EVENT_FILE)



# ==================================================
# HEEL STRIKE DATA
# ==================================================

left = events[
    events.event=="Left Heel Strike"
].copy()


right = events[
    events.event=="Right Heel Strike"
].copy()



# ==================================================
# FUNCTION
# ==================================================

def calculate_stride(event_df):

    frames = event_df.frame.values

    stride=[]

    for i in range(len(frames)-1):

        duration = (
            frames[i+1]-frames[i]
        ) / FPS


        # physiological filter

        if 0.8 <= duration <= 2.0:

            stride.append(duration)


    return stride



left_stride = calculate_stride(left)

right_stride = calculate_stride(right)



all_stride = (
    left_stride+
    right_stride
)



# ==================================================
# STEP TIME
# ==================================================

all_events = events[
    events.event.isin(
        [
            "Left Heel Strike",
            "Right Heel Strike"
        ]
    )
].sort_values(
    "frame"
)


steps = np.diff(
    all_events.frame.values
)/FPS



steps = [
    x for x in steps
    if 0.3 <= x <= 1.5
]



# ==================================================
# CADENCE
# ==================================================

walking_time = (
    gait.time.iloc[-1]
    -
    gait.time.iloc[0]
)


cadence = (
    len(steps)
    /
    walking_time
    *
    60
)


if cadence > 200:
    cadence=np.nan



# ==================================================
# VARIABILITY
# ==================================================

mean_stride=np.mean(all_stride)

std_stride=np.std(all_stride)


cv = (
    std_stride/
    mean_stride*
    100
)



# ==================================================
# SYMMETRY
# ==================================================

left_mean=np.mean(left_stride)

right_mean=np.mean(right_stride)


symmetry = (
    abs(left_mean-right_mean)
    /
    ((left_mean+right_mean)/2)
    *
    100
)



# ==================================================
# STANCE / SWING
# ==================================================

ankle = (
    gait.left_ankle_y+
    gait.right_ankle_y
)/2


threshold=np.percentile(
    ankle,
    35
)


stance_count=sum(
    ankle>threshold
)


total=len(ankle)


stance = (
    stance_count/
    total*
    100
)


swing = 100-stance



# ==================================================
# SAVE TABLE
# ==================================================

result=pd.DataFrame({

"Average Stride Duration (s)":
[np.mean(all_stride)],

"Average Step Duration (s)":
[np.mean(steps)],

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
[cv],

"Symmetry Index (%)":
[symmetry]

})



print("==============================")
print("FINAL FILTERED TEMPORAL RESULTS")
print("==============================")

print(result.to_string(index=False))



result.to_csv(
os.path.join(
OUTPUT,
"final_temporal_parameters.csv"
),
index=False
)



# ==================================================
# PLOTS
# ==================================================

plots=[

(all_stride,
"Stride Duration (s)",
"Fig1_Stride_Duration_Final.png"),


(steps,
"Step Duration (s)",
"Fig2_Step_Duration_Final.png"),


([cadence],
"Cadence (steps/min)",
"Fig3_Cadence_Final.png"),


(right_stride,
"Right Stride Duration (s)",
"Fig4_Right_Stride_Final.png"),


(left_stride,
"Left Stride Duration (s)",
"Fig5_Left_Stride_Final.png"),


([stance],
"Stance (%)",
"Fig6_Stance_Final.png"),


([swing],
"Swing (%)",
"Fig7_Swing_Final.png"),


([cv],
"Stride Variability CV (%)",
"Fig8_Variability_Final.png"),


([symmetry],
"Symmetry Index (%)",
"Fig9_Symmetry_Final.png")

]



for data,title,name in plots:

    plt.figure(figsize=(8,5))

    plt.plot(
        data,
        marker="o"
    )

    plt.title(title)

    plt.xlabel(
        "Gait Cycle"
    )

    plt.ylabel(title)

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
print("FINAL TEMPORAL FILTERING COMPLETE")
print("==============================")

print(
"Saved:",
OUTPUT
)