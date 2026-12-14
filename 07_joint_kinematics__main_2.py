# ============================================================
# 07_joint_kinematics.py
# Chapter 3 - Joint Kinematics Analysis
#
# Calculates:
# - Hip joint angles
# - Knee joint angles
# - Ankle joint angles
# - Range of Motion (ROM)
# - Gait cycle based kinematics
#
# Output:
# output/figures/chapter-3/joint_kinematics
# output/csv/chapter-3/joint_kinematics
# ============================================================


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



# ============================================================
# PROJECT PATHS
# ============================================================


SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


PROJECT_DIR = os.path.dirname(
    os.path.dirname(SCRIPT_DIR)
)



# Input files

DATA_FILE = os.path.join(
    PROJECT_DIR,
    "output",
    "csv",
    "gait_data.csv"
)


EVENT_FILE = os.path.join(
    PROJECT_DIR,
    "output",
    "csv",
    "gait_events.csv"
)



# Chapter 3 output folders

FIGURE_DIR = os.path.join(
    PROJECT_DIR,
    "output",
    "figures",
    "chapter-3",
    "joint_kinematics"
)


CSV_DIR = os.path.join(
    PROJECT_DIR,
    "output",
    "csv",
    "chapter-3",
    "joint_kinematics"
)



os.makedirs(
    FIGURE_DIR,
    exist_ok=True
)


os.makedirs(
    CSV_DIR,
    exist_ok=True
)



print("\n===================================")
print("CHAPTER 3 - JOINT KINEMATICS")
print("===================================\n")



# ============================================================
# ANGLE CALCULATION FUNCTION
# ============================================================


def calculate_angle(point_a, point_b, point_c):

    """
    Calculate angle ABC

    point_b = joint centre
    """


    a = np.array(point_a)

    b = np.array(point_b)

    c = np.array(point_c)



    radians = (
        np.arctan2(
            c[1]-b[1],
            c[0]-b[0]
        )
        -
        np.arctan2(
            a[1]-b[1],
            a[0]-b[0]
        )
    )



    angle = abs(
        radians * 180 / np.pi
    )



    if angle > 180:

        angle = 360 - angle


    return angle




# ============================================================
# ROM FUNCTION
# ============================================================


def calculate_rom(series):

    maximum = series.max()

    minimum = series.min()

    rom = maximum - minimum


    return rom, maximum, minimum





# ============================================================
# LOAD GAIT DATA
# ============================================================


print("Loading gait data...")


if not os.path.exists(DATA_FILE):

    raise FileNotFoundError(
        "\nCannot find gait_data.csv\n"
        f"Expected location:\n{DATA_FILE}"
    )



df = pd.read_csv(
    DATA_FILE
)



print("\nGait data loaded")

print(df.head())



# ============================================================
# REQUIRED COLUMNS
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



if len(missing) > 0:

    raise ValueError(
        "\nMissing columns:\n"
        + "\n".join(missing)
    )



print("\nInput columns verified")



# ============================================================
# INITIALISE ANGLE ARRAYS
# ============================================================


left_knee_angles = []

right_knee_angles = []


left_hip_angles = []

right_hip_angles = []


left_ankle_angles = []

right_ankle_angles = []



print("\nCalculating joint angles...")

# ============================================================
# JOINT ANGLE EXTRACTION
# ============================================================


for index, row in df.iterrows():


    # --------------------------------------------------------
    # LEFT KNEE ANGLE
    # Hip - Knee - Ankle
    # --------------------------------------------------------

    left_knee = calculate_angle(

        [
            row["left_hip_x"],
            row["left_hip_y"]
        ],

        [
            row["left_knee_x"],
            row["left_knee_y"]
        ],

        [
            row["left_ankle_x"],
            row["left_ankle_y"]
        ]

    )



    # --------------------------------------------------------
    # RIGHT KNEE ANGLE
    # --------------------------------------------------------

    right_knee = calculate_angle(

        [
            row["right_hip_x"],
            row["right_hip_y"]
        ],

        [
            row["right_knee_x"],
            row["right_knee_y"]
        ],

        [
            row["right_ankle_x"],
            row["right_ankle_y"]
        ]

    )



    # --------------------------------------------------------
    # LEFT HIP ANGLE
    #
    # Since MediaPipe CSV contains no shoulder coordinates,
    # vertical trunk reference is used
    # --------------------------------------------------------

    left_hip = calculate_angle(

        [
            row["left_knee_x"],
            row["left_knee_y"]
        ],

        [
            row["left_hip_x"],
            row["left_hip_y"]
        ],

        [
            row["left_hip_x"],
            row["left_hip_y"] - 100
        ]

    )



    # --------------------------------------------------------
    # RIGHT HIP ANGLE
    # --------------------------------------------------------

    right_hip = calculate_angle(

        [
            row["right_knee_x"],
            row["right_knee_y"]
        ],

        [
            row["right_hip_x"],
            row["right_hip_y"]
        ],

        [
            row["right_hip_x"],
            row["right_hip_y"] - 100
        ]

    )



    # --------------------------------------------------------
    # LEFT ANKLE ANGLE
    # --------------------------------------------------------

    left_ankle = calculate_angle(

        [
            row["left_knee_x"],
            row["left_knee_y"]
        ],

        [
            row["left_ankle_x"],
            row["left_ankle_y"]
        ],

        [
            row["left_ankle_x"] + 50,
            row["left_ankle_y"]
        ]

    )



    # --------------------------------------------------------
    # RIGHT ANKLE ANGLE
    # --------------------------------------------------------

    right_ankle = calculate_angle(

        [
            row["right_knee_x"],
            row["right_knee_y"]
        ],

        [
            row["right_ankle_x"],
            row["right_ankle_y"]
        ],

        [
            row["right_ankle_x"] + 50,
            row["right_ankle_y"]
        ]

    )



    left_knee_angles.append(left_knee)

    right_knee_angles.append(right_knee)


    left_hip_angles.append(left_hip)

    right_hip_angles.append(right_hip)


    left_ankle_angles.append(left_ankle)

    right_ankle_angles.append(right_ankle)



print("\nJoint angles calculated successfully")



# ============================================================
# ADD ANGLES TO DATAFRAME
# ============================================================


df["Left_Knee_Angle"] = left_knee_angles

df["Right_Knee_Angle"] = right_knee_angles


df["Left_Hip_Angle"] = left_hip_angles

df["Right_Hip_Angle"] = right_hip_angles


df["Left_Ankle_Angle"] = left_ankle_angles

df["Right_Ankle_Angle"] = right_ankle_angles





# ============================================================
# GAIT CYCLE ANALYSIS
# ============================================================


print("\nPerforming gait cycle analysis...")



cycle_results = []



if os.path.exists(EVENT_FILE):


    events = pd.read_csv(EVENT_FILE)


    print("Gait events loaded")


    cycle_number = 1



    for i in range(len(events)-1):


        start_frame = int(
            events.iloc[i]["frame"]
        )


        end_frame = int(
            events.iloc[i+1]["frame"]
        )



        cycle = df[

            (df["frame"] >= start_frame)

            &

            (df["frame"] <= end_frame)

        ]



        if len(cycle) < 5:

            continue



        result = {

            "Gait Cycle":
            cycle_number,


            "Start Frame":
            start_frame,


            "End Frame":
            end_frame,


            "Left Knee ROM":
            calculate_rom(
                cycle["Left_Knee_Angle"]
            )[0],


            "Right Knee ROM":
            calculate_rom(
                cycle["Right_Knee_Angle"]
            )[0],



            "Left Hip ROM":
            calculate_rom(
                cycle["Left_Hip_Angle"]
            )[0],


            "Right Hip ROM":
            calculate_rom(
                cycle["Right_Hip_Angle"]
            )[0],



            "Left Ankle ROM":
            calculate_rom(
                cycle["Left_Ankle_Angle"]
            )[0],


            "Right Ankle ROM":
            calculate_rom(
                cycle["Right_Ankle_Angle"]
            )[0]

        }



        cycle_results.append(result)


        cycle_number += 1



else:


    print(
        "No gait_events.csv found."
    )


    print(
        "Calculating complete sequence ROM."
    )


    cycle_results.append({


        "Gait Cycle":1,


        "Start Frame":
        df["frame"].iloc[0],


        "End Frame":
        df["frame"].iloc[-1],


        "Left Knee ROM":
        calculate_rom(
            df["Left_Knee_Angle"]
        )[0],


        "Right Knee ROM":
        calculate_rom(
            df["Right_Knee_Angle"]
        )[0],


        "Left Hip ROM":
        calculate_rom(
            df["Left_Hip_Angle"]
        )[0],


        "Right Hip ROM":
        calculate_rom(
            df["Right_Hip_Angle"]
        )[0],


        "Left Ankle ROM":
        calculate_rom(
            df["Left_Ankle_Angle"]
        )[0],


        "Right Ankle ROM":
        calculate_rom(
            df["Right_Ankle_Angle"]
        )[0]

    })


print(
    "\nGait cycle analysis completed"
)
# ============================================================
# SAVE CSV RESULTS - CHAPTER 3
# ============================================================


print("\nSaving Chapter 3 results...")



# ------------------------------------------------------------
# Gait cycle summary
# ------------------------------------------------------------

cycle_df = pd.DataFrame(
    cycle_results
)


cycle_output = os.path.join(

    CSV_DIR,

    "joint_kinematics_summary.csv"

)


cycle_df.to_csv(

    cycle_output,

    index=False

)



# ------------------------------------------------------------
# Frame level joint angles
# ------------------------------------------------------------


frame_output = os.path.join(

    CSV_DIR,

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

    "Left_Knee_Angle",

    "Right_Knee_Angle",

    "Left_Hip_Angle",

    "Right_Hip_Angle",

    "Left_Ankle_Angle",

    "Right_Ankle_Angle"

]



for joint in angle_columns:


    statistics.append({


        "Joint":

        joint,


        "Mean Angle (deg)":

        df[joint].mean(),


        "Maximum Angle (deg)":

        df[joint].max(),


        "Minimum Angle (deg)":

        df[joint].min(),


        "Standard Deviation":

        df[joint].std(),


        "ROM (deg)":

        df[joint].max()
        -
        df[joint].min()

    })



statistics_df = pd.DataFrame(

    statistics

)



statistics_output = os.path.join(

    CSV_DIR,

    "kinematic_statistics.csv"

)



statistics_df.to_csv(

    statistics_output,

    index=False

)



print("CSV files saved")



# ============================================================
# CHAPTER 3 FIGURE GENERATION
# ============================================================


print("\nGenerating Chapter 3 figures...")



def create_rom_plot(

    left_column,

    right_column,

    title,

    filename

):


    plt.figure(

        figsize=(10,5)

    )


    plt.plot(

        df["time"],

        df[left_column],

        label="Left"

    )


    plt.plot(

        df["time"],

        df[right_column],

        label="Right"

    )


    plt.xlabel(

        "Time (seconds)"

    )


    plt.ylabel(

        "Joint Angle (degrees)"

    )


    plt.title(

        title

    )


    plt.legend()


    plt.grid(True)



    plt.tight_layout()



    save_path = os.path.join(

        FIGURE_DIR,

        filename

    )



    plt.savefig(

        save_path,

        dpi=300,

        bbox_inches="tight"

    )



    plt.close()



    print(

        "Saved:",

        filename

    )




# ------------------------------------------------------------
# Fig 15 - Knee ROM
# ------------------------------------------------------------


create_rom_plot(

    "Left_Knee_Angle",

    "Right_Knee_Angle",

    "Knee Joint Kinematics",

    "Fig15_Knee_ROM.png"

)



# ------------------------------------------------------------
# Fig 16 - Hip ROM
# ------------------------------------------------------------


create_rom_plot(

    "Left_Hip_Angle",

    "Right_Hip_Angle",

    "Hip Joint Kinematics",

    "Fig16_Hip_ROM.png"

)



# ------------------------------------------------------------
# Fig 17 - Ankle ROM
# ------------------------------------------------------------


create_rom_plot(

    "Left_Ankle_Angle",

    "Right_Ankle_Angle",

    "Ankle Joint Kinematics",

    "Fig17_Ankle_ROM.png"

)



# ============================================================
# FINAL OUTPUT
# ============================================================


print("\n===================================")

print("JOINT KINEMATICS ANALYSIS COMPLETE")

print("===================================")



print("\nCSV OUTPUT:")

print(

    CSV_DIR

)



print("\nFIGURE OUTPUT:")

print(

    FIGURE_DIR

)



print("\nGenerated files:")

print("""

CSV:

1. joint_kinematics_summary.csv
2. joint_angles_per_frame.csv
3. kinematic_statistics.csv


Figures:

4. Fig15_Knee_ROM.png
5. Fig16_Hip_ROM.png
6. Fig17_Ankle_ROM.png

""")