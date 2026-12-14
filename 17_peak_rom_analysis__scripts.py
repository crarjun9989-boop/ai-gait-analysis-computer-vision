# ============================================================
# 17_peak_rom_analysis.py
# CHAPTER 3.4 - PEAK KINEMATIC ANALYSIS
# Range of Motion, Peak Angular Velocity, Peak Acceleration
# ============================================================


import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

BASE_DIR = r"C:\Users\vicky\Gait_Analysis_Project"


# Joint angles

joint_csv = (
    r"C:\Users\vicky\Gait_Analysis_Project"
    r"\output\chapter3_results\csv\chapter-3"
    r"\joint_kinematics\joint_angles_per_frame.csv"
)


# Angular velocity

velocity_csv = (
    r"C:\Users\vicky\Gait_Analysis_Project"
    r"\output\chapter3_results\csv\chapter-3"
    r"\kinematic_parameters\angular_velocity_results.csv"
)


# Acceleration

acc_csv = (
    r"C:\Users\vicky\Gait_Analysis_Project"
    r"\output\chapter3_results\csv\chapter-3"
    r"\kinematic_parameters\acceleration_results.csv"
)


# Output folder

OUTPUT_DIR = (
    r"C:\Users\vicky\Gait_Analysis_Project"
    r"\output\chapter3_results\peak_analysis"
)


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)



# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

print("\nLoading Chapter 3 kinematic data...")


joint_df = pd.read_csv(joint_csv)

vel_df = pd.read_csv(velocity_csv)

acc_df = pd.read_csv(acc_csv)



print("\nJoint angle data loaded:")
print(joint_df.shape)


print("\nVelocity data loaded:")
print(vel_df.shape)


print("\nAcceleration data loaded:")
print(acc_df.shape)



# ------------------------------------------------------------
# RANGE OF MOTION CALCULATION
# ------------------------------------------------------------


print("\nCalculating Range of Motion...")


rom_results = []


for col in joint_df.columns:


    if (
        "angle" in col.lower()
        or "hip" in col.lower()
        or "knee" in col.lower()
        or "ankle" in col.lower()
    ):


        minimum = joint_df[col].min()

        maximum = joint_df[col].max()

        rom = maximum - minimum


        rom_results.append(
            {
                "Joint": col,
                "Minimum Angle (deg)": minimum,
                "Maximum Angle (deg)": maximum,
                "Range of Motion (deg)": rom
            }
        )



rom_df = pd.DataFrame(
    rom_results
)



rom_file = os.path.join(
    OUTPUT_DIR,
    "range_of_motion.csv"
)


rom_df.to_csv(
    rom_file,
    index=False
)


print(
    "ROM saved:",
    rom_file
)
# ------------------------------------------------------------
# PEAK ANGULAR VELOCITY
# ------------------------------------------------------------

print("\nCalculating Peak Angular Velocity...")


velocity_results = []


for col in vel_df.columns:

    numeric_values = pd.to_numeric(
        vel_df[col],
        errors="coerce"
    ).dropna()


    if len(numeric_values) > 0:

        peak_velocity = numeric_values.abs().max()

        velocity_results.append(
            {
                "Joint": col,
                "Peak Angular Velocity (deg/s)": peak_velocity
            }
        )



velocity_peak_df = pd.DataFrame(
    velocity_results
)



velocity_file = os.path.join(
    OUTPUT_DIR,
    "peak_angular_velocity.csv"
)


velocity_peak_df.to_csv(
    velocity_file,
    index=False
)


print(
    "Peak velocity saved:",
    velocity_file
)



# ------------------------------------------------------------
# PEAK ACCELERATION
# ------------------------------------------------------------

print("\nCalculating Peak Angular Acceleration...")


acc_results = []


for col in acc_df.columns:

    numeric_values = pd.to_numeric(
        acc_df[col],
        errors="coerce"
    ).dropna()


    if len(numeric_values) > 0:

        peak_acceleration = numeric_values.abs().max()

        acc_results.append(
            {
                "Joint": col,
                "Peak Acceleration (deg/s2)": peak_acceleration
            }
        )



acc_peak_df = pd.DataFrame(
    acc_results
)



acc_file = os.path.join(
    OUTPUT_DIR,
    "peak_acceleration.csv"
)


acc_peak_df.to_csv(
    acc_file,
    index=False
)


print(
    "Peak acceleration saved:",
    acc_file
)



# ------------------------------------------------------------
# VISUALISATIONS
# ------------------------------------------------------------


print("\nGenerating plots...")



# ROM plot

if not rom_df.empty:

    plt.figure(figsize=(10,5))

    plt.bar(
        rom_df["Joint"],
        rom_df["Range of Motion (deg)"]
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.ylabel(
        "ROM (degrees)"
    )

    plt.title(
        "Joint Range of Motion"
    )

    plt.tight_layout()


    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "range_of_motion.png"
        ),
        dpi=300
    )


    plt.close()



# Angular velocity plot

if not velocity_peak_df.empty:

    plt.figure(figsize=(10,5))


    plt.bar(
        velocity_peak_df["Joint"],
        velocity_peak_df[
            "Peak Angular Velocity (deg/s)"
        ]
    )


    plt.xticks(
        rotation=45,
        ha="right"
    )


    plt.ylabel(
        "Peak Angular Velocity (deg/s)"
    )


    plt.title(
        "Peak Joint Angular Velocity"
    )


    plt.tight_layout()


    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "peak_angular_velocity.png"
        ),
        dpi=300
    )


    plt.close()



# Acceleration plot

if not acc_peak_df.empty:

    plt.figure(figsize=(10,5))


    plt.bar(
        acc_peak_df["Joint"],
        acc_peak_df[
            "Peak Acceleration (deg/s2)"
        ]
    )


    plt.xticks(
        rotation=45,
        ha="right"
    )


    plt.ylabel(
        "Peak Acceleration (deg/s²)"
    )


    plt.title(
        "Peak Joint Angular Acceleration"
    )


    plt.tight_layout()


    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "peak_acceleration.png"
        ),
        dpi=300
    )


    plt.close()



# ------------------------------------------------------------
# FINAL SUMMARY
# ------------------------------------------------------------


print("\n===================================")
print("PEAK ROM ANALYSIS COMPLETED")
print("===================================")


print("\nResults saved in:")

print(OUTPUT_DIR)



print("\nGenerated files:")


for file in os.listdir(OUTPUT_DIR):

    print("-", file)