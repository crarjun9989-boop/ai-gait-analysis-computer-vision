# ============================================================
# 13_angular_momentum.py
#
# Chapter 3.5 Mathematical Modelling of Gait
#
# Parameter:
# Angular Momentum Estimation
#
# Calculates:
#   - Segment angular velocity
#   - Segment moment of inertia
#   - Angular momentum
#
# Model:
#       L = I * omega
#
#       I = m * r^2
#
# Input:
# rotation_matrices.csv
# joint_angles_per_frame.csv
#
# Output:
# angular_momentum_results.csv
# angular_momentum_summary.csv
# Fig28_Segment_Angular_Momentum.png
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

    "rotation_matrices",

    "rotation_matrices.csv"

)





JOINT_FILE = os.path.join(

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

    "angular_momentum"

)





FIGURE_DIR = os.path.join(

    PROJECT_DIR,

    "output",

    "figures",

    "chapter-3",

    "angular_momentum"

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

print("ANGULAR MOMENTUM ESTIMATION")

print("====================================\n")





# ============================================================
# LOAD DATA
# ============================================================


print("Loading rotation data...")



rotation_df = pd.read_csv(

    INPUT_FILE

)



joint_df = pd.read_csv(

    JOINT_FILE

)





print("Rotation data loaded")

print(rotation_df.head())





time = rotation_df["Time"].values





dt = np.mean(

    np.diff(time)

)



print(

    "Frame interval:",

    dt

)





# ============================================================
# ANGLE EXTRACTION
# ============================================================


print("\nExtracting segment angles...")



segments = [

    "Left Thigh",

    "Right Thigh",

    "Left Shank",

    "Right Shank"

]





angle_data = {}



for segment in segments:


    angle_data[segment] = np.radians(

        rotation_df[

            segment + "_Angle_deg"

        ].values

    )





print("Angles extracted")
# ============================================================
# ANGULAR VELOCITY CALCULATION
# ============================================================


print("\nCalculating angular velocity...")



angular_velocity = {}



for segment in segments:


    angular_velocity[segment] = np.gradient(

        angle_data[segment],

        dt

    )





print("Angular velocity calculated")





# ============================================================
# SEGMENT MASS AND LENGTH APPROXIMATION
# ============================================================


# Assumed subject mass (kg)
# Change if required

BODY_MASS = 70



# Approximate body mass percentages

segment_mass_ratio = {


    "Left Thigh":

    0.10,


    "Right Thigh":

    0.10,


    "Left Shank":

    0.05,


    "Right Shank":

    0.05

}





# Approximate segment length in pixels
# Calculated from pose coordinates



segment_lengths = {}





for segment in segments:


    if "Thigh" in segment:


        if "Left" in segment:


            length = np.sqrt(

                (

                joint_df["left_knee_x"]

                -

                joint_df["left_hip_x"]

                )**2

                +

                (

                joint_df["left_knee_y"]

                -

                joint_df["left_hip_y"]

                )**2

            )


        else:


            length = np.sqrt(

                (

                joint_df["right_knee_x"]

                -

                joint_df["right_hip_x"]

                )**2

                +

                (

                joint_df["right_knee_y"]

                -

                joint_df["right_hip_y"]

                )**2

            )





    else:


        if "Left" in segment:


            length = np.sqrt(

                (

                joint_df["left_ankle_x"]

                -

                joint_df["left_knee_x"]

                )**2

                +

                (

                joint_df["left_ankle_y"]

                -

                joint_df["left_knee_y"]

                )**2

            )


        else:


            length = np.sqrt(

                (

                joint_df["right_ankle_x"]

                -

                joint_df["right_knee_x"]

                )**2

                +

                (

                joint_df["right_ankle_y"]

                -

                joint_df["right_knee_y"]

                )**2

            )



    segment_lengths[segment] = np.mean(length)





print("Segment lengths calculated")





# ============================================================
# MOMENT OF INERTIA
# ============================================================


print("\nCalculating moment of inertia...")



moment_inertia = {}



for segment in segments:


    mass = (

        BODY_MASS

        *

        segment_mass_ratio[segment]

    )



    radius = segment_lengths[segment]



    moment_inertia[segment] = (

        mass

        *

        radius**2

    )





print("Moment of inertia calculated")





# ============================================================
# ANGULAR MOMENTUM
# L = I * omega
# ============================================================



momentum_results = []



for i in range(len(time)):


    result = {


        "Frame":

        rotation_df.loc[i,"Frame"],



        "Time":

        time[i]

    }



    for segment in segments:


        L = (

            moment_inertia[segment]

            *

            angular_velocity[segment][i]

        )



        result[

            segment +

            "_Angular_Momentum"

        ] = L



    momentum_results.append(result)





momentum_df = pd.DataFrame(

    momentum_results

)



print("Angular momentum calculated")





# ============================================================
# SAVE RESULTS
# ============================================================


output_file = os.path.join(

    CSV_DIR,

    "angular_momentum_results.csv"

)



momentum_df.to_csv(

    output_file,

    index=False

)



print(

    "Saved:",

    output_file

)
# ============================================================
# SUMMARY STATISTICS
# ============================================================


print("\nCreating angular momentum summary...")



summary_results = []



for segment in segments:


    column = (

        segment

        +

        "_Angular_Momentum"

    )


    values = momentum_df[column].values



    summary_results.append({


        "Segment":

        segment,


        "Maximum Angular Momentum":

        np.max(values),


        "Minimum Angular Momentum":

        np.min(values),


        "Mean Angular Momentum":

        np.mean(values),


        "Peak Absolute Angular Momentum":

        np.max(np.abs(values))

    })





summary_df = pd.DataFrame(

    summary_results

)



summary_file = os.path.join(

    CSV_DIR,

    "angular_momentum_summary.csv"

)



summary_df.to_csv(

    summary_file,

    index=False

)



print(

    "Summary saved:",

    summary_file

)





# ============================================================
# FIGURE 28
# SEGMENT ANGULAR MOMENTUM
# ============================================================


print("\nGenerating angular momentum plot...")



plt.figure(

    figsize=(12,6)

)



for segment in segments:


    plt.plot(

        time,

        momentum_df[

            segment +

            "_Angular_Momentum"

        ],

        label=segment

    )





plt.xlabel(

    "Time (seconds)"

)



plt.ylabel(

    "Angular Momentum (kg·pixel²/s)"

)



plt.title(

    "Lower Limb Segment Angular Momentum During Gait"

)



plt.legend()



plt.grid(True)



plt.tight_layout()





figure_path = os.path.join(

    FIGURE_DIR,

    "Fig28_Segment_Angular_Momentum.png"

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
# FINAL MESSAGE
# ============================================================


print("\n====================================")

print("ANGULAR MOMENTUM ESTIMATION COMPLETE")

print("====================================")



print("""

Generated CSV:

1. angular_momentum_results.csv

2. angular_momentum_summary.csv



Generated Figure:

3. Fig28_Segment_Angular_Momentum.png


""")



print("CSV Location:")

print(CSV_DIR)



print("\nFigure Location:")

print(FIGURE_DIR)
