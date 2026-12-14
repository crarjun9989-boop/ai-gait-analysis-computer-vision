# ============================================================
# 11_numerical_integration.py
#
# Chapter 3.5 Mathematical Modelling of Gait
#
# Parameter:
# Numerical Integration
#
# Calculates:
#   - Velocity from acceleration
#   - Displacement from velocity
#
# Method:
#   Cumulative trapezoidal integration
#
# Input:
# kinematic_velocity_acceleration_per_frame.csv
#
# Output:
# numerical_integration_results.csv
# Fig24, Fig25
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

    "kinematic_parameters",

    "kinematic_velocity_acceleration_per_frame.csv"

)



CSV_DIR = os.path.join(

    PROJECT_DIR,

    "output",

    "csv",

    "chapter-3",

    "numerical_integration"

)



FIGURE_DIR = os.path.join(

    PROJECT_DIR,

    "output",

    "figures",

    "chapter-3",

    "numerical_integration"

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
print("NUMERICAL INTEGRATION ANALYSIS")
print("====================================\n")





# ============================================================
# LOAD DATA
# ============================================================


print("Loading acceleration data...")


df = pd.read_csv(

    INPUT_FILE

)



print("Data loaded")

print(df.head())





# ============================================================
# TIME STEP
# ============================================================


time = df["time"].values


dt = np.mean(

    np.diff(time)

)



print(

    "Time interval:",

    dt

)





# ============================================================
# TRAPEZOIDAL INTEGRATION FUNCTION
# ============================================================


def integrate_signal(

        signal,

        time

):

    return np.cumsum(

        (

            signal[:-1]

            +

            signal[1:]

        )

        /

        2

        *

        np.diff(time)

    )



print("Integration function ready")
# ============================================================
# NUMERICAL INTEGRATION
# ACCELERATION -> VELOCITY -> DISPLACEMENT
# ============================================================


print("\nPerforming numerical integration...")



# ============================================================
# LEFT ANKLE
# ============================================================


left_acceleration = (

    df["left_ankle_acceleration"]

    .values

)



left_velocity = integrate_signal(

    left_acceleration,

    time

)



# Add initial condition

left_velocity = np.insert(

    left_velocity,

    0,

    0

)



left_displacement = integrate_signal(

    left_velocity,

    time

)



left_displacement = np.insert(

    left_displacement,

    0,

    0

)





# ============================================================
# RIGHT ANKLE
# ============================================================


right_acceleration = (

    df["right_ankle_acceleration"]

    .values

)



right_velocity = integrate_signal(

    right_acceleration,

    time

)



right_velocity = np.insert(

    right_velocity,

    0,

    0

)



right_displacement = integrate_signal(

    right_velocity,

    time

)



right_displacement = np.insert(

    right_displacement,

    0,

    0

)



print("Integration completed")





# ============================================================
# CREATE OUTPUT DATAFRAME
# ============================================================


integration_df = pd.DataFrame({


    "Frame":

    df["frame"],



    "Time (s)":

    time,



    "Left Acceleration":

    left_acceleration,



    "Right Acceleration":

    right_acceleration,



    "Left Velocity":

    left_velocity,



    "Right Velocity":

    right_velocity,



    "Left Displacement":

    left_displacement,



    "Right Displacement":

    right_displacement


})





# ============================================================
# SAVE CSV
# ============================================================


output_file = os.path.join(

    CSV_DIR,

    "numerical_integration_results.csv"

)



integration_df.to_csv(

    output_file,

    index=False

)



print(

    "Saved:",

    output_file

)





# ============================================================
# SUMMARY VALUES
# ============================================================


summary = pd.DataFrame([



{

"Parameter":

"Left ankle maximum velocity",


"Value":

np.max(

    np.abs(left_velocity)

)

},



{

"Parameter":

"Right ankle maximum velocity",


"Value":

np.max(

    np.abs(right_velocity)

)

},



{

"Parameter":

"Left ankle displacement",


"Value":

left_displacement[-1]

},



{

"Parameter":

"Right ankle displacement",


"Value":

right_displacement[-1]

}



])





summary_file = os.path.join(

    CSV_DIR,

    "integration_summary.csv"

)



summary.to_csv(

    summary_file,

    index=False

)



print(

    "Summary saved"

)
# ============================================================
# FIGURE GENERATION
# ============================================================


print("\nGenerating numerical integration plots...")



# ============================================================
# FIG 24
# INTEGRATED VELOCITY PROFILE
# ============================================================


plt.figure(

    figsize=(10,5)

)



plt.plot(

    time,

    left_velocity,

    label="Left Ankle Velocity"

)



plt.plot(

    time,

    right_velocity,

    label="Right Ankle Velocity"

)



plt.xlabel(

    "Time (seconds)"

)



plt.ylabel(

    "Velocity (pixels/s)"

)



plt.title(

    "Integrated Velocity Profile During Gait"

)



plt.legend()



plt.grid(True)



plt.tight_layout()



velocity_plot = os.path.join(

    FIGURE_DIR,

    "Fig24_Integrated_Velocity.png"

)



plt.savefig(

    velocity_plot,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved Fig24"

)





# ============================================================
# FIG 25
# INTEGRATED DISPLACEMENT PROFILE
# ============================================================


plt.figure(

    figsize=(10,5)

)



plt.plot(

    time,

    left_displacement,

    label="Left Ankle Displacement"

)



plt.plot(

    time,

    right_displacement,

    label="Right Ankle Displacement"

)



plt.xlabel(

    "Time (seconds)"

)



plt.ylabel(

    "Displacement (pixels)"

)



plt.title(

    "Integrated Displacement Profile During Gait"

)



plt.legend()



plt.grid(True)



plt.tight_layout()



displacement_plot = os.path.join(

    FIGURE_DIR,

    "Fig25_Integrated_Displacement.png"

)



plt.savefig(

    displacement_plot,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved Fig25"

)





# ============================================================
# FINAL MESSAGE
# ============================================================


print("\n====================================")

print("NUMERICAL INTEGRATION COMPLETE")

print("====================================")



print("""

Generated CSV:

1. numerical_integration_results.csv

2. integration_summary.csv



Generated Figures:

3. Fig24_Integrated_Velocity.png

4. Fig25_Integrated_Displacement.png


""")



print("CSV Location:")

print(CSV_DIR)



print("\nFigure Location:")

print(FIGURE_DIR)

