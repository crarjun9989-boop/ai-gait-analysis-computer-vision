# ============================================================
# 08_angular_velocity_acceleration.py
#
# Chapter 3.4 - Kinematic Parameters
#
# Calculates:
#   - Joint angular velocity
#   - Peak angular velocity
#   - Linear velocity
#   - Linear acceleration
#   - Peak acceleration
#
# Input:
#   joint_angles_per_frame.csv
#
# Output:
#   Chapter 3 kinematic parameters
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



FIGURE_DIR = os.path.join(

    PROJECT_DIR,

    "output",

    "figures",

    "chapter-3",

    "kinematic_parameters"

)



CSV_DIR = os.path.join(

    PROJECT_DIR,

    "output",

    "csv",

    "chapter-3",

    "kinematic_parameters"

)



os.makedirs(
    FIGURE_DIR,
    exist_ok=True
)


os.makedirs(
    CSV_DIR,
    exist_ok=True
)



print("\n====================================")
print("CHAPTER 3.4")
print("KINEMATIC PARAMETER ANALYSIS")
print("====================================\n")



# ============================================================
# LOAD DATA
# ============================================================


print("Loading joint kinematics data...")


if not os.path.exists(INPUT_FILE):

    raise FileNotFoundError(

        f"Cannot find:\n{INPUT_FILE}"

    )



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
    "\nFrame interval:",
    dt,
    "seconds"
)



# ============================================================
# FUNCTIONS
# ============================================================


def angular_velocity(angle):

    return np.gradient(
        angle,
        dt
    )



def linear_velocity(position):

    return np.gradient(
        position,
        dt
    )



def acceleration(velocity):

    return np.gradient(
        velocity,
        dt
    )



print("\nFunctions loaded")
# ============================================================
# ANGULAR VELOCITY CALCULATION
# ============================================================


print("\nCalculating angular velocity...")



# ----------------------------
# Knee angular velocity
# ----------------------------


df["left_knee_angular_velocity"] = angular_velocity(

    df["left_knee_angle"].values

)


df["right_knee_angular_velocity"] = angular_velocity(

    df["right_knee_angle"].values

)



# ----------------------------
# Hip angular velocity
# ----------------------------


df["left_hip_angular_velocity"] = angular_velocity(

    df["left_hip_angle"].values

)


df["right_hip_angular_velocity"] = angular_velocity(

    df["right_hip_angle"].values

)



# ----------------------------
# Ankle angular velocity
# ----------------------------


df["left_ankle_angular_velocity"] = angular_velocity(

    df["left_ankle_angle"].values

)


df["right_ankle_angular_velocity"] = angular_velocity(

    df["right_ankle_angle"].values

)



print("Angular velocity calculated")



# ============================================================
# PEAK ANGULAR VELOCITY RESULTS
# ============================================================


angular_results = []



angular_parameters = [

    ("Left Knee",
     "left_knee_angular_velocity"),


    ("Right Knee",
     "right_knee_angular_velocity"),


    ("Left Hip",
     "left_hip_angular_velocity"),


    ("Right Hip",
     "right_hip_angular_velocity"),


    ("Left Ankle",
     "left_ankle_angular_velocity"),


    ("Right Ankle",
     "right_ankle_angular_velocity")

]



for name, column in angular_parameters:


    angular_results.append({

        "Joint":

        name,


        "Peak Angular Velocity (deg/s)":

        np.max(
            np.abs(
                df[column]
            )
        ),


        "Mean Angular Velocity (deg/s)":

        np.mean(
            np.abs(
                df[column]
            )
        ),


        "Angular Velocity STD":

        np.std(
            df[column]
        )

    })



angular_df = pd.DataFrame(

    angular_results

)



angular_output = os.path.join(

    CSV_DIR,

    "angular_velocity_results.csv"

)



angular_df.to_csv(

    angular_output,

    index=False

)



print(
    "Angular velocity CSV saved"
)





# ============================================================
# LINEAR VELOCITY CALCULATION
# ANKLE TRAJECTORY
# ============================================================


print("\nCalculating linear acceleration...")



# Left ankle

left_velocity_x = linear_velocity(

    df["left_ankle_x"].values

)


left_velocity_y = linear_velocity(

    df["left_ankle_y"].values

)



# Right ankle

right_velocity_x = linear_velocity(

    df["right_ankle_x"].values

)


right_velocity_y = linear_velocity(

    df["right_ankle_y"].values

)



# Resultant velocity

left_resultant_velocity = np.sqrt(

    left_velocity_x**2

    +

    left_velocity_y**2

)



right_resultant_velocity = np.sqrt(

    right_velocity_x**2

    +

    right_velocity_y**2

)



# ============================================================
# ACCELERATION PROFILE
# ============================================================


left_acceleration = acceleration(

    left_resultant_velocity

)



right_acceleration = acceleration(

    right_resultant_velocity

)



df["left_ankle_acceleration"] = left_acceleration


df["right_ankle_acceleration"] = right_acceleration



print(
    "Acceleration calculated"
)



# ============================================================
# PEAK ACCELERATION RESULTS
# ============================================================


acceleration_results = [


    {

        "Segment":
        "Left Ankle",


        "Peak Acceleration (pixel/s2)":
        np.max(
            np.abs(
                left_acceleration
            )
        ),


        "Mean Acceleration (pixel/s2)":
        np.mean(
            np.abs(
                left_acceleration
            )
        )

    },


    {

        "Segment":
        "Right Ankle",


        "Peak Acceleration (pixel/s2)":
        np.max(
            np.abs(
                right_acceleration
            )
        ),


        "Mean Acceleration (pixel/s2)":
        np.mean(
            np.abs(
                right_acceleration
            )
        )

    }

]



acceleration_df = pd.DataFrame(

    acceleration_results

)



acceleration_output = os.path.join(

    CSV_DIR,

    "acceleration_results.csv"

)



acceleration_df.to_csv(

    acceleration_output,

    index=False

)



print(
    "Acceleration CSV saved"
)

# ============================================================
# CHAPTER 3 FIGURES
# ============================================================


print("\nGenerating Chapter 3 plots...")



def create_plot(

    x,

    y1,

    y2,

    label1,

    label2,

    title,

    ylabel,

    filename

):


    plt.figure(

        figsize=(10,5)

    )


    plt.plot(

        x,

        y1,

        label=label1

    )


    plt.plot(

        x,

        y2,

        label=label2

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





# ============================================================
# FIG 18
# KNEE ANGULAR VELOCITY
# ============================================================


create_plot(

    df["time"],


    df["left_knee_angular_velocity"],


    df["right_knee_angular_velocity"],


    "Left Knee",


    "Right Knee",


    "Knee Angular Velocity During Gait",


    "Angular Velocity (deg/s)",


    "Fig18_Knee_Angular_Velocity.png"

)





# ============================================================
# FIG 19
# ANKLE ANGULAR VELOCITY
# ============================================================


create_plot(

    df["time"],


    df["left_ankle_angular_velocity"],


    df["right_ankle_angular_velocity"],


    "Left Ankle",


    "Right Ankle",


    "Ankle Angular Velocity During Gait",


    "Angular Velocity (deg/s)",


    "Fig19_Ankle_Angular_Velocity.png"

)





# ============================================================
# FIG 20
# LINEAR ACCELERATION
# ============================================================


create_plot(

    df["time"],


    df["left_ankle_acceleration"],


    df["right_ankle_acceleration"],


    "Left Ankle",


    "Right Ankle",


    "Linear Acceleration Profile During Gait",


    "Acceleration (pixels/s²)",


    "Fig20_Linear_Acceleration.png"

)





# ============================================================
# SAVE COMPLETE DATA
# ============================================================


frame_output = os.path.join(

    CSV_DIR,

    "kinematic_velocity_acceleration_per_frame.csv"

)



df.to_csv(

    frame_output,

    index=False

)



# ============================================================
# FINAL MESSAGE
# ============================================================


print("\n====================================")

print("KINEMATIC ANALYSIS COMPLETE")

print("====================================")



print("\nSaved CSV files:")

print(

    CSV_DIR

)



print("\nSaved Figures:")

print(

    FIGURE_DIR

)



print("""

Generated:

CSV:
1. angular_velocity_results.csv
2. acceleration_results.csv
3. kinematic_velocity_acceleration_per_frame.csv


Figures:
4. Fig18_Knee_Angular_Velocity.png
5. Fig19_Ankle_Angular_Velocity.png
6. Fig20_Linear_Acceleration.png

""")
