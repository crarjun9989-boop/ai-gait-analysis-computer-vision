# ============================================================
# 12_com_estimation.py
#
# Chapter 3.5 Mathematical Modelling of Gait
#
# Centre of Mass (CoM) Estimation
#
# Input:
# joint_angles_per_frame.csv
#
# Calculates:
#   - Estimated CoM position
#   - CoM velocity
#   - CoM displacement
#
# Output:
#   com_trajectory.csv
#   com_summary.csv
#   Fig26_Centre_of_Mass_Trajectory.png
#   Fig27_CoM_Velocity.png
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

    "com_estimation"

)



FIGURE_DIR = os.path.join(

    PROJECT_DIR,

    "output",

    "figures",

    "chapter-3",

    "com_estimation"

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

print("CENTRE OF MASS ESTIMATION")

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





time = df["time"].values



dt = np.mean(

    np.diff(time)

)



print(

    "Frame interval:",

    dt

)





# ============================================================
# MIDPOINT FUNCTION
# ============================================================


def midpoint(

        x1,

        y1,

        x2,

        y2

):

    return (

        (x1+x2)/2,

        (y1+y2)/2

    )
# ============================================================
# CENTRE OF MASS CALCULATION
# Simplified 2D Anthropometric Model
# ============================================================


print("\nCalculating Centre of Mass...")



# Storage

com_results = []



com_x_values = []

com_y_values = []





# ============================================================
# FRAME BY FRAME CALCULATION
# ============================================================


for i in range(len(df)):


    row = df.iloc[i]



    # ------------------------------------
    # Pelvis / Hip Centre
    # ------------------------------------

    hip_x, hip_y = midpoint(

        row["left_hip_x"],

        row["left_hip_y"],

        row["right_hip_x"],

        row["right_hip_y"]

    )





    # ------------------------------------
    # Knee Centre
    # ------------------------------------

    knee_x, knee_y = midpoint(

        row["left_knee_x"],

        row["left_knee_y"],

        row["right_knee_x"],

        row["right_knee_y"]

    )





    # ------------------------------------
    # Ankle Centre
    # ------------------------------------

    ankle_x, ankle_y = midpoint(

        row["left_ankle_x"],

        row["left_ankle_y"],

        row["right_ankle_x"],

        row["right_ankle_y"]

    )





    # ------------------------------------
    # Simplified CoM Model
    #
    # Pelvis contributes most
    # Lower limb contribution included
    #
    # CoM =
    # 55% Hip
    # 30% Knee
    # 15% Ankle
    # ------------------------------------


    com_x = (

        0.55 * hip_x

        +

        0.30 * knee_x

        +

        0.15 * ankle_x

    )



    com_y = (

        0.55 * hip_y

        +

        0.30 * knee_y

        +

        0.15 * ankle_y

    )





    com_x_values.append(

        com_x

    )



    com_y_values.append(

        com_y

    )





    com_results.append({


        "Frame":

        row["frame"],



        "Time":

        row["time"],



        "CoM_X":

        com_x,



        "CoM_Y":

        com_y


    })





print("CoM position calculated")





# ============================================================
# VELOCITY CALCULATION
# ============================================================


com_x_values = np.array(

    com_x_values

)



com_y_values = np.array(

    com_y_values

)



# Numerical differentiation

com_velocity_x = np.gradient(

    com_x_values,

    dt

)



com_velocity_y = np.gradient(

    com_y_values,

    dt

)



com_velocity = np.sqrt(

    com_velocity_x**2

    +

    com_velocity_y**2

)





# ============================================================
# DISPLACEMENT CALCULATION
# ============================================================


initial_x = com_x_values[0]

initial_y = com_y_values[0]



com_displacement = np.sqrt(

    (

        com_x_values - initial_x

    )**2

    +

    (

        com_y_values - initial_y

    )**2

)





print("CoM velocity calculated")

print("CoM displacement calculated")





# ============================================================
# ADD VELOCITY AND DISPLACEMENT
# ============================================================


for i in range(len(com_results)):


    com_results[i]["CoM_Velocity"] = (

        com_velocity[i]

    )


    com_results[i]["CoM_Displacement"] = (

        com_displacement[i]

    )





# ============================================================
# SAVE TRAJECTORY CSV
# ============================================================


com_df = pd.DataFrame(

    com_results

)



trajectory_file = os.path.join(

    CSV_DIR,

    "com_trajectory.csv"

)



com_df.to_csv(

    trajectory_file,

    index=False

)



print(

    "Saved:",

    trajectory_file

)
# ============================================================
# SUMMARY STATISTICS
# ============================================================


summary = pd.DataFrame([


    {

        "Parameter":

        "Maximum CoM velocity (pixels/s)",


        "Value":

        np.max(com_velocity)

    },


    {

        "Parameter":

        "Average CoM velocity (pixels/s)",


        "Value":

        np.mean(com_velocity)

    },


    {

        "Parameter":

        "Total CoM displacement (pixels)",


        "Value":

        com_displacement[-1]

    },


    {

        "Parameter":

        "CoM vertical range (pixels)",


        "Value":

        np.max(com_y_values)

        -

        np.min(com_y_values)

    }


])





summary_file = os.path.join(

    CSV_DIR,

    "com_summary.csv"

)



summary.to_csv(

    summary_file,

    index=False

)



print(

    "Saved:",

    summary_file

)





# ============================================================
# FIGURE 26
# CoM TRAJECTORY
# ============================================================


print("\nGenerating CoM trajectory plot...")



plt.figure(

    figsize=(8,6)

)



plt.plot(

    com_x_values,

    com_y_values

)



plt.xlabel(

    "Horizontal Position (pixels)"

)



plt.ylabel(

    "Vertical Position (pixels)"

)



plt.title(

    "Estimated Centre of Mass Trajectory During Gait"

)



# Image coordinates increase downward

plt.gca().invert_yaxis()



plt.grid(True)



plt.tight_layout()



fig26 = os.path.join(

    FIGURE_DIR,

    "Fig26_Centre_of_Mass_Trajectory.png"

)



plt.savefig(

    fig26,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved:",

    fig26

)





# ============================================================
# FIGURE 27
# CoM VELOCITY PROFILE
# ============================================================


plt.figure(

    figsize=(10,5)

)



plt.plot(

    time,

    com_velocity

)



plt.xlabel(

    "Time (seconds)"

)



plt.ylabel(

    "Velocity (pixels/s)"

)



plt.title(

    "Centre of Mass Velocity During Gait"

)



plt.grid(True)



plt.tight_layout()



fig27 = os.path.join(

    FIGURE_DIR,

    "Fig27_CoM_Velocity.png"

)



plt.savefig(

    fig27,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved:",

    fig27

)





# ============================================================
# FINAL MESSAGE
# ============================================================


print("\n====================================")

print("CENTRE OF MASS ESTIMATION COMPLETE")

print("====================================")



print("""

Generated Files:

CSV:

1. com_trajectory.csv

2. com_summary.csv


Figures:

3. Fig26_Centre_of_Mass_Trajectory.png

4. Fig27_CoM_Velocity.png


""")



print("CSV folder:")

print(CSV_DIR)



print("\nFigure folder:")

print(FIGURE_DIR)