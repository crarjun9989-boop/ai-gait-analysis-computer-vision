import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


# ===============================
# PATHS
# ===============================

BASE = r"C:\Users\vicky\Gait_Analysis_Project"

INPUT = os.path.join(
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
    "chapter-3"
)

os.makedirs(
    OUTPUT,
    exist_ok=True
)


# ===============================
# CALIBRATION
# ===============================

REFERENCE_HEIGHT_CM = 175

PIXEL_HEIGHT = 218.67

CM_PER_PIXEL = (
    REFERENCE_HEIGHT_CM /
    PIXEL_HEIGHT
)


print(
    "Pixel scale:",
    CM_PER_PIXEL,
    "cm/pixel"
)


# ===============================
# LOAD DATA
# ===============================

gait = pd.read_csv(INPUT)

events = pd.read_csv(EVENT_FILE)


fps = 29.97


# ===============================
# USE ONLY ONE VIDEO SEQUENCE
# ===============================

gait = gait.iloc[:3123]


# ===============================
# DISTANCE CALCULATION
# ===============================

def distance(x1,y1,x2,y2):

    return np.sqrt(
        (x2-x1)**2 +
        (y2-y1)**2
    )


# ankle displacement

gait["ankle_distance_px"] = distance(
    gait.left_ankle_x,
    gait.left_ankle_y,
    gait.right_ankle_x,
    gait.right_ankle_y
)


gait["step_width_cm"] = (
    gait.ankle_distance_px *
    CM_PER_PIXEL
)


# filter

gait = gait[
    (gait.step_width_cm > 5) &
    (gait.step_width_cm < 40)
]


# ===============================
# STRIDE LENGTH
# ===============================


left = gait[
    ["frame",
     "left_ankle_x",
     "left_ankle_y"]
]


right = gait[
    ["frame",
     "right_ankle_x",
     "right_ankle_y"]
]


left_step = distance(
    left.left_ankle_x.shift(),
    left.left_ankle_y.shift(),
    left.left_ankle_x,
    left.left_ankle_y
)


right_step = distance(
    right.right_ankle_x.shift(),
    right.right_ankle_y.shift(),
    right.right_ankle_x,
    right.right_ankle_y
)


step_length_px = pd.concat(
    [
        left_step,
        right_step
    ]
)


step_length_cm = (
    step_length_px *
    CM_PER_PIXEL
)


step_length_cm = step_length_cm[
    (step_length_cm > 10) &
    (step_length_cm < 150)
]


stride_length_cm = (
    step_length_cm * 2
)


# ===============================
# TIME AND SPEED
# ===============================

duration = (
    len(gait) /
    fps
)


distance_m = (
    stride_length_cm.sum()
    /
    100
)


speed = (
    distance_m /
    duration
)


# ===============================
# SAVE RESULTS
# ===============================


results = pd.DataFrame({

"Average Step Length (cm)":
[
step_length_cm.mean()
],

"Average Stride Length (cm)":
[
stride_length_cm.mean()
],

"Distance Travelled (m)":
[
distance_m
],

"Walking Speed (m/s)":
[
speed
],

"Average Step Width (cm)":
[
gait.step_width_cm.mean()
]

})


results.to_csv(
os.path.join(
OUTPUT,
"corrected_spatial_parameters.csv"
),
index=False
)


# ===============================
# PLOTS
# ===============================


plots = [

(
"Average Step Length (cm)",
step_length_cm,
"Fig10_Average_Step_Length_cm.png"
),

(
"Average Stride Length (cm)",
stride_length_cm,
"Fig11_Average_Stride_Length_cm.png"
),

(
"Step Width (cm)",
gait.step_width_cm,
"Fig14_Average_Step_Width_cm.png"
)

]


for title,data,name in plots:

    plt.figure(figsize=(10,5))

    plt.plot(
        data.values[:250]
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



# speed and distance summary plots

for title,value,name in [

(
"Distance Travelled (m)",
distance_m,
"Fig12_Distance_Travelled_m.png"
),

(
"Walking Speed (m/s)",
speed,
"Fig13_Walking_Speed_ms.png"
)

]:

    plt.figure(figsize=(8,5))

    plt.bar(
        [title],
        [value]
    )

    plt.ylabel(title)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT,
            name
        ),
        dpi=300
    )

    plt.close()



print("==============================")
print("CORRECTED SPATIAL PARAMETERS DONE")
print("==============================")

print(results)
print("Saved:",OUTPUT)
