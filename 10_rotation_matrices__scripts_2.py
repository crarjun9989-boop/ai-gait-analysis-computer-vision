# ============================================================
# 10_rotation_matrices.py
#
# Chapter 3.5 Mathematical Modelling of Gait
#
# Parameter:
# Rotation Matrices and Segment Orientation
#
# Calculates:
#   - Thigh orientation
#   - Shank orientation
#   - Foot orientation
#   - 2D Rotation matrices
#
# Input:
# joint_angles_per_frame.csv
#
# Output:
# rotation_matrices.csv
# Fig23_Segment_Orientation.png
# ============================================================


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



# ============================================================
# PATH SETTINGS
# ============================================================


SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


PROJECT_DIR = os.path.dirname(
    os.path.dirname(SCRIPT_DIR)
)



INPUT_FILE = os.path.join(

    PROJECT_DIR,

    "output",

    "csv",

    "chapter-3",

    "joint_kinematics",

    "joint_angles_per_frame.csv"

)



CSV_DIR = os.path.join(

    PROJECT_DIR,

    "output",

    "csv",

    "chapter-3",

    "rotation_matrices"

)



FIGURE_DIR = os.path.join(

    PROJECT_DIR,

    "output",

    "figures",

    "chapter-3",

    "rotation_matrices"

)



os.makedirs(

    CSV_DIR,

    exist_ok=True

)



os.makedirs(

    FIGURE_DIR,

    exist_ok=True

)



print("\n====================================")
print("CHAPTER 3.5")
print("ROTATION MATRIX ANALYSIS")
print("====================================\n")





# ============================================================
# LOAD DATA
# ============================================================


print("Loading gait coordinates...")


df = pd.read_csv(

    INPUT_FILE

)



print("Data loaded")

print(df.head())





# ============================================================
# FUNCTIONS
# ============================================================


def calculate_orientation(

        x1,

        y1,

        x2,

        y2

):

    """
    Calculates segment angle
    """

    dx = x2 - x1

    dy = y2 - y1


    angle = np.arctan2(

        dy,

        dx

    )


    return angle





def rotation_matrix(theta):

    """

    2D rotation matrix


    R =
    [ cos -sin ]
    [ sin  cos ]

    """


    return (

        np.cos(theta),

        -np.sin(theta),

        np.sin(theta),

        np.cos(theta)

    )



print("Functions created")
# ============================================================
# SEGMENT ORIENTATION CALCULATION
# ============================================================


print("\nCalculating segment orientations...")



# Store results

rotation_results = []



# Store angles for plotting

orientation_data = {

    "time": df["time"].values,

    "Left Thigh": [],

    "Right Thigh": [],

    "Left Shank": [],

    "Right Shank": [],

    "Left Foot": [],

    "Right Foot": []

}





# ============================================================
# FRAME-BY-FRAME ROTATION MATRIX CALCULATION
# ============================================================


for i in range(len(df)):


    row = df.iloc[i]



    # ----------------------------
    # Left thigh
    # Hip -> Knee
    # ----------------------------


    left_thigh_angle = calculate_orientation(

        row["left_hip_x"],

        row["left_hip_y"],

        row["left_knee_x"],

        row["left_knee_y"]

    )



    # ----------------------------
    # Right thigh
    # ----------------------------


    right_thigh_angle = calculate_orientation(

        row["right_hip_x"],

        row["right_hip_y"],

        row["right_knee_x"],

        row["right_knee_y"]

    )



    # ----------------------------
    # Left shank
    # Knee -> Ankle
    # ----------------------------


    left_shank_angle = calculate_orientation(

        row["left_knee_x"],

        row["left_knee_y"],

        row["left_ankle_x"],

        row["left_ankle_y"]

    )



    # ----------------------------
    # Right shank
    # ----------------------------


    right_shank_angle = calculate_orientation(

        row["right_knee_x"],

        row["right_knee_y"],

        row["right_ankle_x"],

        row["right_ankle_y"]

    )



    # ----------------------------
    # Left foot
    # Ankle direction
    # ----------------------------


    left_foot_angle = calculate_orientation(

        row["left_knee_x"],

        row["left_knee_y"],

        row["left_ankle_x"],

        row["left_ankle_y"]

    )



    # ----------------------------
    # Right foot
    # ----------------------------


    right_foot_angle = calculate_orientation(

        row["right_knee_x"],

        row["right_knee_y"],

        row["right_ankle_x"],

        row["right_ankle_y"]

    )




    segments = {


        "Left Thigh":

        left_thigh_angle,


        "Right Thigh":

        right_thigh_angle,


        "Left Shank":

        left_shank_angle,


        "Right Shank":

        right_shank_angle,


        "Left Foot":

        left_foot_angle,


        "Right Foot":

        right_foot_angle


    }



    # Save angles and matrices


    result = {


        "Frame":

        row["frame"],


        "Time":

        row["time"]

    }



    for name, angle in segments.items():


        cos_theta, neg_sin_theta, sin_theta, cos_theta2 = rotation_matrix(

            angle

        )


        # degrees for interpretation


        result[name + "_Angle_deg"] = np.degrees(

            angle

        )


        result[name + "_R11"] = cos_theta


        result[name + "_R12"] = neg_sin_theta


        result[name + "_R21"] = sin_theta


        result[name + "_R22"] = cos_theta2



        orientation_data[name].append(

            np.degrees(angle)

        )



    rotation_results.append(

        result

    )





print("Rotation matrices calculated")





# ============================================================
# SAVE CSV
# ============================================================


rotation_df = pd.DataFrame(

    rotation_results

)



output_file = os.path.join(

    CSV_DIR,

    "rotation_matrices.csv"

)



rotation_df.to_csv(

    output_file,

    index=False

)



print(

    "Saved:",

    output_file

)
# ============================================================
# FIGURE GENERATION
# ============================================================


print("\nGenerating segment orientation plot...")



plt.figure(

    figsize=(12,6)

)



plt.plot(

    orientation_data["time"],

    orientation_data["Left Thigh"],

    label="Left Thigh"

)



plt.plot(

    orientation_data["time"],

    orientation_data["Right Thigh"],

    label="Right Thigh"

)



plt.plot(

    orientation_data["time"],

    orientation_data["Left Shank"],

    label="Left Shank"

)



plt.plot(

    orientation_data["time"],

    orientation_data["Right Shank"],

    label="Right Shank"

)



plt.plot(

    orientation_data["time"],

    orientation_data["Left Foot"],

    label="Left Foot"

)



plt.plot(

    orientation_data["time"],

    orientation_data["Right Foot"],

    label="Right Foot"

)



plt.xlabel(

    "Time (seconds)"

)



plt.ylabel(

    "Segment Orientation Angle (degrees)"

)



plt.title(

    "Lower Limb Segment Orientation During Gait"

)



plt.legend()



plt.grid(True)



plt.tight_layout()





figure_path = os.path.join(

    FIGURE_DIR,

    "Fig23_Segment_Orientation.png"

)



plt.savefig(

    figure_path,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved:",

    figure_path

)





# ============================================================
# SUMMARY STATISTICS
# ============================================================


summary = []



for segment in orientation_data:


    if segment == "time":

        continue



    values = np.array(

        orientation_data[segment]

    )



    summary.append({


        "Segment":

        segment,


        "Maximum Angle (deg)":

        np.max(values),


        "Minimum Angle (deg)":

        np.min(values),


        "Range of Motion (deg)":

        np.max(values)

        -

        np.min(values)

    })





summary_df = pd.DataFrame(

    summary

)



summary_file = os.path.join(

    CSV_DIR,

    "segment_orientation_summary.csv"

)



summary_df.to_csv(

    summary_file,

    index=False

)



# ============================================================
# FINAL MESSAGE
# ============================================================


print("\n====================================")

print("ROTATION MATRIX ANALYSIS COMPLETE")

print("====================================")



print("""

Generated CSV:

1. rotation_matrices.csv

2. segment_orientation_summary.csv



Generated Figure:

3. Fig23_Segment_Orientation.png


""")



print("CSV saved at:")

print(CSV_DIR)



print("\nFigures saved at:")

print(FIGURE_DIR)
