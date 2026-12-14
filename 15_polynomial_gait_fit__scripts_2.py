# ============================================================
# 15_polynomial_gait_fit.py
#
# Chapter 3.5 Mathematical Modelling of Gait
#
# Parameter:
# Polynomial / Curve Fitting of Gait Trajectories
#
# Calculates:
#   - Polynomial coefficients
#   - Reconstructed gait trajectories
#   - RMSE fitting error
#
# Input:
# joint_angles_per_frame.csv
#
# Model:
#
# y = a0+a1x+a2x^2+...+anx^n
#
# Output:
#   polynomial_coefficients.csv
#   polynomial_reconstruction.csv
#   polynomial_error_summary.csv
#   Fig31_Knee_Polynomial_Fit.png
#   Fig32_Ankle_Polynomial_Fit.png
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

    "polynomial_fit"

)





FIGURE_DIR = os.path.join(

    PROJECT_DIR,

    "output",

    "figures",

    "chapter-3",

    "polynomial_fit"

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

print("POLYNOMIAL GAIT TRAJECTORY FITTING")

print("====================================\n")





# ============================================================
# LOAD DATA
# ============================================================


print("Loading gait kinematics data...")



df = pd.read_csv(

    INPUT_FILE

)



print("Data loaded")

print(df.head())





# ============================================================
# NORMALISE GAIT TIME
# ============================================================


time = df["time"].values



phase = np.linspace(

    0,

    1,

    len(time)

)



# ============================================================
# SELECT GAIT SIGNALS
# ============================================================


left_knee = df["left_knee_angle"].values

right_knee = df["right_knee_angle"].values



left_ankle = df["left_ankle_angle"].values

right_ankle = df["right_ankle_angle"].values





print("Gait trajectories extracted")
# ============================================================
# POLYNOMIAL FIT FUNCTION
# ============================================================


def polynomial_fit(

        x,

        y,

        degree=5

):


    """

    Fits polynomial curve

    Returns:

    coefficients

    fitted curve

    RMSE


    """


    coefficients = np.polyfit(

        x,

        y,

        degree

    )



    polynomial = np.poly1d(

        coefficients

    )



    fitted = polynomial(

        x

    )



    rmse = np.sqrt(

        np.mean(

            (

                y - fitted

            )**2

        )

    )



    return (

        coefficients,

        fitted,

        rmse

    )





# ============================================================
# APPLY POLYNOMIAL MODEL
# ============================================================


print("\nPerforming polynomial fitting...")



DEGREE = 5





signals = {


    "Left Knee":

    left_knee,


    "Right Knee":

    right_knee,


    "Left Ankle":

    left_ankle,


    "Right Ankle":

    right_ankle


}





coefficients_results = []



reconstruction_results = []



error_results = []





for name, signal in signals.items():



    coeffs, fitted, rmse = polynomial_fit(

        phase,

        signal,

        DEGREE

    )





    print(

        name,

        "RMSE:",

        rmse

    )





    # Save coefficients


    row = {


        "Joint":

        name


    }



    for i, value in enumerate(coeffs):


        row[

            "Coefficient_" +

            str(i)

        ] = value



    coefficients_results.append(row)





    # Save reconstruction


    for i in range(len(phase)):


        reconstruction_results.append({



            "Joint":

            name,



            "Gait_Phase":

            phase[i],



            "Original":

            signal[i],



            "Polynomial_Fit":

            fitted[i]



        })





    error_results.append({


        "Joint":

        name,


        "Polynomial_Degree":

        DEGREE,


        "RMSE":

        rmse


    })





print("Polynomial fitting completed")





# ============================================================
# SAVE COEFFICIENT CSV
# ============================================================


coeff_df = pd.DataFrame(

    coefficients_results

)



coeff_file = os.path.join(

    CSV_DIR,

    "polynomial_coefficients.csv"

)



coeff_df.to_csv(

    coeff_file,

    index=False

)



print(

    "Saved:",

    coeff_file

)





# ============================================================
# SAVE RECONSTRUCTION CSV
# ============================================================


reconstruction_df = pd.DataFrame(

    reconstruction_results

)



reconstruction_file = os.path.join(

    CSV_DIR,

    "polynomial_reconstruction.csv"

)



reconstruction_df.to_csv(

    reconstruction_file,

    index=False

)



print(

    "Saved:",

    reconstruction_file

)





# ============================================================
# SAVE ERROR SUMMARY
# ============================================================


error_df = pd.DataFrame(

    error_results

)



error_file = os.path.join(

    CSV_DIR,

    "polynomial_error_summary.csv"

)



error_df.to_csv(

    error_file,

    index=False

)



print(

    "Saved:",

    error_file

)
# ============================================================
# FIGURE 31
# KNEE POLYNOMIAL FIT
# ============================================================


print("\nGenerating knee polynomial plot...")



plt.figure(

    figsize=(10,5)

)



# Left knee

left_poly = np.poly1d(

    np.polyfit(

        phase,

        left_knee,

        DEGREE

    )

)



# Right knee

right_poly = np.poly1d(

    np.polyfit(

        phase,

        right_knee,

        DEGREE

    )

)





plt.plot(

    phase,

    left_knee,

    label="Left Knee Original"

)



plt.plot(

    phase,

    left_poly(phase),

    linestyle="--",

    label="Left Knee Polynomial"

)



plt.plot(

    phase,

    right_knee,

    label="Right Knee Original"

)



plt.plot(

    phase,

    right_poly(phase),

    linestyle="--",

    label="Right Knee Polynomial"

)



plt.xlabel(

    "Normalised Gait Cycle"

)



plt.ylabel(

    "Knee Angle (degrees)"

)



plt.title(

    "Polynomial Curve Fitting of Knee Joint Trajectory"

)



plt.legend()



plt.grid(True)



plt.tight_layout()



fig31 = os.path.join(

    FIGURE_DIR,

    "Fig31_Knee_Polynomial_Fit.png"

)



plt.savefig(

    fig31,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved:",

    fig31

)





# ============================================================
# FIGURE 32
# ANKLE POLYNOMIAL FIT
# ============================================================


print("\nGenerating ankle polynomial plot...")



plt.figure(

    figsize=(10,5)

)



left_ankle_poly = np.poly1d(

    np.polyfit(

        phase,

        left_ankle,

        DEGREE

    )

)



right_ankle_poly = np.poly1d(

    np.polyfit(

        phase,

        right_ankle,

        DEGREE

    )

)





plt.plot(

    phase,

    left_ankle,

    label="Left Ankle Original"

)



plt.plot(

    phase,

    left_ankle_poly(phase),

    linestyle="--",

    label="Left Ankle Polynomial"

)



plt.plot(

    phase,

    right_ankle,

    label="Right Ankle Original"

)



plt.plot(

    phase,

    right_ankle_poly(phase),

    linestyle="--",

    label="Right Ankle Polynomial"

)



plt.xlabel(

    "Normalised Gait Cycle"

)



plt.ylabel(

    "Ankle Angle (degrees)"

)



plt.title(

    "Polynomial Curve Fitting of Ankle Joint Trajectory"

)



plt.legend()



plt.grid(True)



plt.tight_layout()



fig32 = os.path.join(

    FIGURE_DIR,

    "Fig32_Ankle_Polynomial_Fit.png"

)



plt.savefig(

    fig32,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved:",

    fig32

)





# ============================================================
# FINAL MESSAGE
# ============================================================


print("\n====================================")

print("POLYNOMIAL GAIT FIT COMPLETE")

print("====================================")



print("""

Generated CSV:

1. polynomial_coefficients.csv

2. polynomial_reconstruction.csv

3. polynomial_error_summary.csv



Generated Figures:

4. Fig31_Knee_Polynomial_Fit.png

5. Fig32_Ankle_Polynomial_Fit.png


""")



print("CSV Location:")

print(CSV_DIR)



print("\nFigure Location:")

print(FIGURE_DIR)
