import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


# ===============================
# PATHS
# ===============================

BASE = r"C:\Users\vicky\Gait_Analysis_Project"

GAIT_DATA = os.path.join(
    BASE,
    "output",
    "csv files",
    "gait_data.csv"
)

EVENT_DATA = os.path.join(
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
# CAMERA CALIBRATION
# ===============================

REFERENCE_HEIGHT_CM = 175

PIXEL_HEIGHT = 218.67


CM_PER_PIXEL = (
    REFERENCE_HEIGHT_CM /
    PIXEL_HEIGHT
)


print(
    "Calibration:",
    CM_PER_PIXEL,
    "cm/pixel"
)



# ===============================
# LOAD DATA
# ===============================

gait = pd.read_csv(GAIT_DATA)

events = pd.read_csv(EVENT_DATA)



# ===============================
# FPS
# ===============================

FPS = 29.97



# ===============================
# HEEL STRIKE EVENTS
# ===============================


left_hs = events[
    events.event=="Left Heel Strike"
]


right_hs = events[
    events.event=="Right Heel Strike"
]



# ===============================
# FUNCTION
# ===============================


def calculate_stride(events, side):


    lengths=[]


    for i in range(len(events)-1):


        f1 = int(events.iloc[i].frame)

        f2 = int(events.iloc[i+1].frame)


        p1 = gait[
            gait.frame==f1
        ]


        p2 = gait[
            gait.frame==f2
        ]


        if len(p1)==0 or len(p2)==0:
            continue


        if side=="left":

            x1=p1.left_ankle_x.values[0]
            y1=p1.left_ankle_y.values[0]

            x2=p2.left_ankle_x.values[0]
            y2=p2.left_ankle_y.values[0]


        else:

            x1=p1.right_ankle_x.values[0]
            y1=p1.right_ankle_y.values[0]

            x2=p2.right_ankle_x.values[0]
            y2=p2.right_ankle_y.values[0]


        distance_px=np.sqrt(
            (x2-x1)**2+
            (y2-y1)**2
        )


        distance_cm=(
            distance_px*
            CM_PER_PIXEL
        )


        lengths.append(distance_cm)


    return lengths




left_stride = calculate_stride(
    left_hs,
    "left"
)


right_stride = calculate_stride(
    right_hs,
    "right"
)



stride_lengths = (
    left_stride+
    right_stride
)



# filtering

stride_lengths = [
x for x in stride_lengths
if 40 < x < 180
]



average_stride=np.mean(
    stride_lengths
)



average_step=(
    average_stride/2
)



# ===============================
# WALKING SPEED
# ===============================


time_duration = (
    gait.time.iloc[-1]
    -
    gait.time.iloc[0]
)


distance_m = (
    sum(stride_lengths)
    /
    100
)


speed = (
    distance_m /
    time_duration
)



# ===============================
# STEP WIDTH
# ===============================


width=[]


for i,row in gait.iterrows():


    d=np.sqrt(
        (row.left_ankle_x-row.right_ankle_x)**2+
        (row.left_ankle_y-row.right_ankle_y)**2
    )


    width.append(
        d*CM_PER_PIXEL
    )



width=[
x for x in width
if 5<x<40
]


average_width=np.mean(width)



# ===============================
# SAVE RESULTS
# ===============================


results=pd.DataFrame({

"Average Step Length (cm)":
[average_step],

"Average Stride Length (cm)":
[average_stride],

"Distance Travelled (m)":
[distance_m],

"Walking Speed (m/s)":
[speed],

"Average Step Width (cm)":
[average_width]

})


results.to_csv(
os.path.join(
OUTPUT,
"heelstrike_spatial_parameters.csv"
),
index=False
)



# ===============================
# FIGURES
# ===============================


plots=[

(
stride_lengths,
"Stride Length (cm)",
"Fig11_Average_Stride_Length_cm.png"
),

(
[stride_lengths[i]/2 for i in range(len(stride_lengths))],
"Step Length (cm)",
"Fig10_Average_Step_Length_cm.png"
)

]


for data,title,name in plots:


    plt.figure(figsize=(10,5))


    plt.plot(data)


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



print("==============================")
print("HEEL STRIKE SPATIAL ANALYSIS COMPLETE")
print("==============================")

print(results)

print(
"Saved:",
OUTPUT
)