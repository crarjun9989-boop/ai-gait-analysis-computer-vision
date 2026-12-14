# ============================================================
# 07_joint_kinematics.py
# Joint Kinematics Analysis for Gait
# MediaPipe Pose based gait analysis
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# PATH SETTINGS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_FILE = os.path.join(
    BASE_DIR,
    "data",
    "gait_data.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "joint_kinematics"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# ANGLE CALCULATION FUNCTIONS
# ============================================================

def calculate_angle(a, b, c):
    """
    Calculate angle ABC in degrees

    a = first point
    b = joint centre
    c = third point
    """

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(
        c[1]-b[1],
        c[0]-b[0]
    ) - np.arctan2(
        a[1]-b[1],
        a[0]-b[0]
    )

    angle = np.abs(
        radians * 180.0 / np.pi
    )

    if angle > 180:
        angle = 360 - angle

    return angle



# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading gait data...")

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        f"\nCannot find gait_data.csv\n"
        f"Expected location:\n{DATA_FILE}"
    )


df = pd.read_csv(DATA_FILE)


print("\nData loaded successfully")
print(df.head())


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [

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


missing = []

for col in required_columns:

    if col not in df.columns:
        missing.append(col)


if missing:

    raise ValueError(
        "\nMissing columns:\n"
        + "\n".join(missing)
    )



# ============================================================
# CALCULATE JOINT ANGLES
# ============================================================


print("\nCalculating joint angles...")


left_knee_angles = []
right_knee_angles = []

left_hip_angles = []
right_hip_angles = []

left_ankle_angles = []
right_ankle_angles = []


for index,row in df.iterrows():


    # --------------------------
    # LEFT KNEE
    # Hip-Knee-Ankle
    # --------------------------

    left_knee = calculate_angle(
        [
            row.left_hip_x,
            row.left_hip_y
        ],

        [
            row.left_knee_x,
            row.left_knee_y
        ],

        [
            row.left_ankle_x,
            row.left_ankle_y
        ]
    )


    # --------------------------
    # RIGHT KNEE
    # --------------------------

    right_knee = calculate_angle(
        [
            row.right_hip_x,
            row.right_hip_y
        ],

        [
            row.right_knee_x,
            row.right_knee_y
        ],

        [
            row.right_ankle_x,
            row.right_ankle_y
        ]
    )


    # --------------------------
    # LEFT HIP
    # Shoulder approximation not
    # available, use trunk vertical
    # --------------------------

    left_hip = calculate_angle(
        [
            row.left_knee_x,
            row.left_knee_y
        ],

        [
            row.left_hip_x,
            row.left_hip_y
        ],

        [
            row.left_hip_x,
            row.left_hip_y-100
        ]
    )


    # --------------------------
    # RIGHT HIP
    # --------------------------

    right_hip = calculate_angle(
        [
            row.right_knee_x,
            row.right_knee_y
        ],

        [
            row.right_hip_x,
            row.right_hip_y
        ],

        [
            row.right_hip_x,
            row.right_hip_y-100
        ]
    )


    # --------------------------
    # LEFT ANKLE
    # --------------------------

    left_ankle = calculate_angle(
        [
            row.left_knee_x,
            row.left_knee_y
        ],

        [
            row.left_ankle_x,
            row.left_ankle_y
        ],

        [
            row.left_ankle_x+50,
            row.left_ankle_y
        ]
    )


    # --------------------------
    # RIGHT ANKLE
    # --------------------------

    right_ankle = calculate_angle(
        [
            row.right_knee_x,
            row.right_knee_y
        ],

        [
            row.right_ankle_x,
            row.right_ankle_y
        ],

        [
            row.right_ankle_x+50,
            row.right_ankle_y
        ]
    )


    left_knee_angles.append(left_knee)
    right_knee_angles.append(right_knee)

    left_hip_angles.append(left_hip)
    right_hip_angles.append(right_hip)

    left_ankle_angles.append(left_ankle)
    right_ankle_angles.append(right_ankle)



# ============================================================
# ADD RESULTS TO DATAFRAME
# ============================================================

df["left_knee_angle"] = left_knee_angles
df["right_knee_angle"] = right_knee_angles

df["left_hip_angle"] = left_hip_angles
df["right_hip_angle"] = right_hip_angles

df["left_ankle_angle"] = left_ankle_angles
df["right_ankle_angle"] = right_ankle_angles


print("\nJoint angles calculated successfully")

# ============================================================
# GAIT CYCLE BASED ANALYSIS
# ============================================================

print("\nPerforming gait cycle analysis...")


# ------------------------------------------------------------
# Detect gait cycles
# ------------------------------------------------------------

cycle_file = os.path.join(
    BASE_DIR,
    "data",
    "gait_events.csv"
)


if os.path.exists(cycle_file):

    events = pd.read_csv(cycle_file)

    print("Gait events loaded")

else:

    print(
        "\nNo gait_events.csv found."
    )

    print(
        "Using full walking sequence as one cycle"
    )

    events = None



# ============================================================
# FUNCTION FOR ROM
# ============================================================

def calculate_rom(values):

    maximum = np.max(values)

    minimum = np.min(values)

    rom = maximum - minimum

    return rom, maximum, minimum



# ============================================================
# SUMMARY CALCULATION
# ============================================================


results = []


if events is not None and len(events) > 0:


    cycle_number = 1


    for i in range(len(events)-1):


        start_frame = int(
            events.iloc[i]["frame"]
        )

        end_frame = int(
            events.iloc[i+1]["frame"]
        )


        cycle_data = df[
            (df["frame"] >= start_frame)
            &
            (df["frame"] <= end_frame)
        ]


        if len(cycle_data) < 5:
            continue



        parameters = {}


        parameters["Gait Cycle"] = cycle_number

        parameters["Start Frame"] = start_frame

        parameters["End Frame"] = end_frame



        # Knee ROM

        parameters["Left Knee ROM"] = calculate_rom(
            cycle_data["left_knee_angle"]
        )[0]


        parameters["Right Knee ROM"] = calculate_rom(
            cycle_data["right_knee_angle"]
        )[0]



        # Hip ROM

        parameters["Left Hip ROM"] = calculate_rom(
            cycle_data["left_hip_angle"]
        )[0]


        parameters["Right Hip ROM"] = calculate_rom(
            cycle_data["right_hip_angle"]
        )[0]



        # Ankle ROM

        parameters["Left Ankle ROM"] = calculate_rom(
            cycle_data["left_ankle_angle"]
        )[0]


        parameters["Right Ankle ROM"] = calculate_rom(
            cycle_data["right_ankle_angle"]
        )[0]



        # Mean angles

        parameters["Mean Left Knee"] = (
            cycle_data["left_knee_angle"].mean()
        )

        parameters["Mean Right Knee"] = (
            cycle_data["right_knee_angle"].mean()
        )


        results.append(parameters)


        cycle_number += 1



else:


    parameters = {

        "Gait Cycle":1,

        "Start Frame":df.frame.iloc[0],

        "End Frame":df.frame.iloc[-1],

        "Left Knee ROM":
        calculate_rom(df.left_knee_angle)[0],

        "Right Knee ROM":
        calculate_rom(df.right_knee_angle)[0],

        "Left Hip ROM":
        calculate_rom(df.left_hip_angle)[0],

        "Right Hip ROM":
        calculate_rom(df.right_hip_angle)[0],

        "Left Ankle ROM":
        calculate_rom(df.left_ankle_angle)[0],

        "Right Ankle ROM":
        calculate_rom(df.right_ankle_angle)[0],

        "Mean Left Knee":
        df.left_knee_angle.mean(),

        "Mean Right Knee":
        df.right_knee_angle.mean()

    }


    results.append(parameters)



# ============================================================
# SAVE RESULTS
# ============================================================


kinematic_df = pd.DataFrame(results)


csv_output = os.path.join(
    OUTPUT_DIR,
    "joint_kinematics_summary.csv"
)


kinematic_df.to_csv(
    csv_output,
    index=False
)


print(
    "\nSaved:"
)

print(csv_output)



# ============================================================
# SAVE FRAME LEVEL DATA
# ============================================================


frame_output = os.path.join(
    OUTPUT_DIR,
    "joint_angles_per_frame.csv"
)


df.to_csv(
    frame_output,
    index=False
)



# ============================================================
# STATISTICAL SUMMARY
# ============================================================


statistics = []


angle_columns = [

    "left_knee_angle",
    "right_knee_angle",

    "left_hip_angle",
    "right_hip_angle",

    "left_ankle_angle",
    "right_ankle_angle"

]


for col in angle_columns:


    statistics.append({

        "Joint":col,

        "Mean":
        df[col].mean(),

        "Maximum":
        df[col].max(),

        "Minimum":
        df[col].min(),

        "Standard Deviation":
        df[col].std(),

        "ROM":
        df[col].max()-df[col].min()

    })



statistics_df = pd.DataFrame(
    statistics
)


statistics_file = os.path.join(
    OUTPUT_DIR,
    "kinematic_statistics.csv"
)


statistics_df.to_csv(
    statistics_file,
    index=False
)



print(
    "Statistics saved"
)



# ============================================================
# PLOTS
# ============================================================


print("\nGenerating plots...")



def save_plot(column1,column2,title,ylabel,filename):


    plt.figure(figsize=(10,5))


    plt.plot(
        df["time"],
        df[column1],
        label=column1
    )


    plt.plot(
        df["time"],
        df[column2],
        label=column2
    )


    plt.xlabel(
        "Time (seconds)"
    )


    plt.ylabel(
        ylabel
    )


    plt.title(
        title
    )


    plt.legend()

    plt.grid(True)


    plt.tight_layout()


    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            filename
        ),
        dpi=300
    )


    plt.close()



# Knee

save_plot(

    "left_knee_angle",

    "right_knee_angle",

    "Knee Joint Kinematics",

    "Angle (degrees)",

    "knee_rom.png"

)



# Hip

save_plot(

    "left_hip_angle",

    "right_hip_angle",

    "Hip Joint Kinematics",

    "Angle (degrees)",

    "hip_rom.png"

)



# Ankle

save_plot(

    "left_ankle_angle",

    "right_ankle_angle",

    "Ankle Joint Kinematics",

    "Angle (degrees)",

    "ankle_rom.png"

)



# ============================================================
# FINAL MESSAGE
# ============================================================


print("\n===================================")

print("JOINT KINEMATICS ANALYSIS COMPLETE")

print("===================================")


print(
    "\nOutputs created in:"
)

print(
    OUTPUT_DIR
)

print(
    """
Generated files:

1. joint_kinematics_summary.csv
2. joint_angles_per_frame.csv
3. kinematic_statistics.csv

Plots:

4. knee_rom.png
5. hip_rom.png
6. ankle_rom.png

"""
)
print("JOINT KINEMATICS ANALYSIS COMPLETE")