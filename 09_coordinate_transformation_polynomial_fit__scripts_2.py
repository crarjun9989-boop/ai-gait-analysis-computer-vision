# ============================================================
# 09_coordinate_transformation_polynomial_fit.py
#
# Chapter 3.5 - Mathematical Modelling of Gait
#
# Calculates:
#
# 1. Coordinate Transformation
# 2. Polynomial Curve Fitting
# 3. Gait trajectory modelling
# 4. RMSE fitting error
#
# Input:
# joint_angles_per_frame.csv
#
# Output:
# Chapter 3 mathematical modelling results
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

    "mathematical_modelling"

)



CSV_DIR = os.path.join(

    PROJECT_DIR,

    "output",

    "csv",

    "chapter-3",

    "mathematical_modelling"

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

print("CHAPTER 3.5")

print("MATHEMATICAL MODELLING OF GAIT")

print("====================================\n")





# ============================================================
# LOAD DATA
# ============================================================


print("Loading gait coordinates...")



if not os.path.exists(INPUT_FILE):

    raise FileNotFoundError(

        INPUT_FILE

    )



df = pd.read_csv(

    INPUT_FILE

)



print("Data loaded")

print(df.head())





# ============================================================
# COORDINATE TRANSFORMATION
# BODY CENTRED SYSTEM
# ============================================================


print("\nPerforming coordinate transformation...")



# Left side

df["left_ankle_X_body"] = (

    df["left_ankle_x"]

    -

    df["left_hip_x"]

)



df["left_ankle_Y_body"] = (

    df["left_ankle_y"]

    -

    df["left_hip_y"]

)





# Right side

df["right_ankle_X_body"] = (

    df["right_ankle_x"]

    -

    df["right_hip_x"]

)



df["right_ankle_Y_body"] = (

    df["right_ankle_y"]

    -

    df["right_hip_y"]

)



# Knee transformation


df["left_knee_X_body"] = (

    df["left_knee_x"]

    -

    df["left_hip_x"]

)



df["left_knee_Y_body"] = (

    df["left_knee_y"]

    -

    df["left_hip_y"]

)



df["right_knee_X_body"] = (

    df["right_knee_x"]

    -

    df["right_hip_x"]

)



df["right_knee_Y_body"] = (

    df["right_knee_y"]

    -

    df["right_hip_y"]

)



print("Coordinate transformation completed")
# ============================================================
# SAVE COORDINATE TRANSFORMED DATA
# ============================================================


coordinate_output = os.path.join(

    CSV_DIR,

    "coordinate_transformed_gait.csv"

)



df.to_csv(

    coordinate_output,

    index=False

)



print(

    "Coordinate transformed CSV saved"

)





# ============================================================
# POLYNOMIAL CURVE FITTING
# ============================================================


print("\nPerforming polynomial trajectory fitting...")



# Time axis

time = df["time"].values



# Polynomial order

POLY_ORDER = 3





def polynomial_fit(

    x,

    y

):

    """

    Cubic polynomial fitting

    y = ax3 + bx2 + cx + d

    """


    coefficients = np.polyfit(

        x,

        y,

        POLY_ORDER

    )


    polynomial = np.poly1d(

        coefficients

    )


    fitted_y = polynomial(

        x

    )


    rmse = np.sqrt(

        np.mean(

            (

                y

                -

                fitted_y

            )**2

        )

    )


    return (

        coefficients,

        fitted_y,

        rmse

    )





# ============================================================
# TRAJECTORY DATA
# ============================================================


trajectories = {



    "Left Ankle":

    (

        df["left_ankle_X_body"],

        df["left_ankle_Y_body"]

    ),



    "Right Ankle":

    (

        df["right_ankle_X_body"],

        df["right_ankle_Y_body"]

    ),



    "Left Knee":

    (

        df["left_knee_X_body"],

        df["left_knee_Y_body"]

    ),



    "Right Knee":

    (

        df["right_knee_X_body"],

        df["right_knee_Y_body"]

    )



}





polynomial_results = []



fitted_data = {}



for name, (x,y) in trajectories.items():


    coefficients, fitted_y, rmse = polynomial_fit(

        time,

        y

    )


    fitted_data[name] = fitted_y



    polynomial_results.append({


        "Joint":

        name,


        "Polynomial Order":

        POLY_ORDER,


        "Coefficient a":

        coefficients[0],


        "Coefficient b":

        coefficients[1],


        "Coefficient c":

        coefficients[2],


        "Coefficient d":

        coefficients[3],


        "RMSE":

        rmse

    })



    print(

        name,

        "RMSE:",

        round(rmse,4)

    )





# ============================================================
# SAVE POLYNOMIAL RESULTS
# ============================================================


polynomial_df = pd.DataFrame(

    polynomial_results

)



poly_output = os.path.join(

    CSV_DIR,

    "trajectory_polynomial_coefficients.csv"

)



polynomial_df.to_csv(

    poly_output,

    index=False

)



print(

    "Polynomial coefficients saved"

)

# ============================================================
# FIGURE GENERATION
# ============================================================


print("\nGenerating Chapter 3.5 figures...")



# ============================================================
# FIG 21
# ANKLE TRAJECTORY POLYNOMIAL FIT
# ============================================================


plt.figure(

    figsize=(10,5)

)



plt.plot(

    time,

    df["left_ankle_Y_body"],

    label="Left Ankle Actual"

)



plt.plot(

    time,

    fitted_data["Left Ankle"],

    label="Left Ankle Polynomial Fit"

)



plt.plot(

    time,

    df["right_ankle_Y_body"],

    label="Right Ankle Actual"

)



plt.plot(

    time,

    fitted_data["Right Ankle"],

    label="Right Ankle Polynomial Fit"

)



plt.xlabel(

    "Time (seconds)"

)



plt.ylabel(

    "Body-centred Y Position (pixels)"

)



plt.title(

    "Ankle Trajectory Polynomial Curve Fitting"

)



plt.legend()



plt.grid(True)



plt.tight_layout()



ankle_plot = os.path.join(

    FIGURE_DIR,

    "Fig21_Ankle_Trajectory_Polynomial_Fit.png"

)



plt.savefig(

    ankle_plot,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved Fig21"

)





# ============================================================
# FIG 22
# KNEE TRAJECTORY POLYNOMIAL FIT
# ============================================================



plt.figure(

    figsize=(10,5)

)



plt.plot(

    time,

    df["left_knee_Y_body"],

    label="Left Knee Actual"

)



plt.plot(

    time,

    fitted_data["Left Knee"],

    label="Left Knee Polynomial Fit"

)



plt.plot(

    time,

    df["right_knee_Y_body"],

    label="Right Knee Actual"

)



plt.plot(

    time,

    fitted_data["Right Knee"],

    label="Right Knee Polynomial Fit"

)



plt.xlabel(

    "Time (seconds)"

)



plt.ylabel(

    "Body-centred Y Position (pixels)"

)



plt.title(

    "Knee Trajectory Polynomial Curve Fitting"

)



plt.legend()



plt.grid(True)



plt.tight_layout()



knee_plot = os.path.join(

    FIGURE_DIR,

    "Fig22_Knee_Trajectory_Polynomial_Fit.png"

)



plt.savefig(

    knee_plot,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved Fig22"

)





# ============================================================
# SAVE COMPLETE DATA
# ============================================================


complete_output = os.path.join(

    CSV_DIR,

    "mathematical_modelling_complete.csv"

)



df.to_csv(

    complete_output,

    index=False

)





# ============================================================
# FINAL MESSAGE
# ============================================================


print("\n====================================")

print("MATHEMATICAL MODELLING COMPLETE")

print("====================================")



print("\nCSV OUTPUT:")

print(

    CSV_DIR

)



print("\nFIGURE OUTPUT:")

print(

    FIGURE_DIR

)



print("""

Generated Files:

CSV:

1. coordinate_transformed_gait.csv

2. trajectory_polynomial_coefficients.csv

3. mathematical_modelling_complete.csv



Figures:

4. Fig21_Ankle_Trajectory_Polynomial_Fit.png

5. Fig22_Knee_Trajectory_Polynomial_Fit.png


""")



