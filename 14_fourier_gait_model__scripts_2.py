# ============================================================
# 14_fourier_gait_model.py
#
# Chapter 3.5 Mathematical Modelling of Gait
#
# Parameter:
# Fourier Series Representation of Gait Cycles
#
# Calculates:
#   - Fourier coefficients
#   - Harmonic components
#   - Reconstructed gait waveform
#
# Input:
# joint_angles_per_frame.csv
#
# Model:
#
# x(t)=a0+sum(an*cos(nwt)+bn*sin(nwt))
#
# Output:
#   fourier_coefficients.csv
#   fourier_reconstruction.csv
#   Fig29_Knee_Fourier_Reconstruction.png
#   Fig30_Fourier_Harmonic_Contribution.png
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

    "fourier_model"

)





FIGURE_DIR = os.path.join(

    PROJECT_DIR,

    "output",

    "figures",

    "chapter-3",

    "fourier_model"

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

print("FOURIER GAIT MODEL")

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





time = df["time"].values





# Select knee angle signals

left_knee = df["left_knee_angle"].values

right_knee = df["right_knee_angle"].values





print("Knee angle signals extracted")





# ============================================================
# NORMALISE GAIT CYCLE
# ============================================================


N_POINTS = 200



phase = np.linspace(

    0,

    1,

    N_POINTS

)



left_cycle = np.interp(

    phase,

    np.linspace(0,1,len(left_knee)),

    left_knee

)



right_cycle = np.interp(

    phase,

    np.linspace(0,1,len(right_knee)),

    right_knee

)



print("Gait cycle normalisation completed")
# ============================================================
# FOURIER SERIES FUNCTION
# ============================================================


def fourier_fit(signal, harmonics=10):


    N = len(signal)


    t = np.arange(N) / N



    # Mean value

    a0 = np.mean(signal)



    reconstructed = np.ones(N) * a0



    coefficients = []



    coefficients.append({

        "Harmonic":

        0,


        "a_n":

        a0,


        "b_n":

        0

    })





    # Fourier harmonics

    for n in range(1, harmonics + 1):


        omega = 2*np.pi*n



        a_n = (

            2/N

            *

            np.sum(

                signal *

                np.cos(omega*t)

            )

        )



        b_n = (

            2/N

            *

            np.sum(

                signal *

                np.sin(omega*t)

            )

        )





        reconstructed += (

            a_n *

            np.cos(omega*t)

            +

            b_n *

            np.sin(omega*t)

        )





        coefficients.append({


            "Harmonic":

            n,


            "a_n":

            a_n,


            "b_n":

            b_n



        })





    return reconstructed, coefficients





# ============================================================
# APPLY FOURIER MODEL
# ============================================================


print("\nCalculating Fourier reconstruction...")



HARMONICS = 10





left_reconstructed, left_coefficients = fourier_fit(

    left_cycle,

    HARMONICS

)



right_reconstructed, right_coefficients = fourier_fit(

    right_cycle,

    HARMONICS

)





print("Fourier reconstruction completed")





# ============================================================
# SAVE COEFFICIENTS
# ============================================================


coefficients = []



for i in range(len(left_coefficients)):


    coefficients.append({


        "Harmonic":

        left_coefficients[i]["Harmonic"],



        "Left_a_n":

        left_coefficients[i]["a_n"],



        "Left_b_n":

        left_coefficients[i]["b_n"],



        "Right_a_n":

        right_coefficients[i]["a_n"],



        "Right_b_n":

        right_coefficients[i]["b_n"]


    })





coeff_df = pd.DataFrame(

    coefficients

)





coeff_file = os.path.join(

    CSV_DIR,

    "fourier_coefficients.csv"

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
# SAVE RECONSTRUCTION DATA
# ============================================================


reconstruction_df = pd.DataFrame({


    "Gait_Phase":

    phase,



    "Left_Knee_Original":

    left_cycle,



    "Left_Knee_Reconstructed":

    left_reconstructed,



    "Right_Knee_Original":

    right_cycle,



    "Right_Knee_Reconstructed":

    right_reconstructed



})





reconstruction_file = os.path.join(

    CSV_DIR,

    "fourier_reconstruction.csv"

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
# FIGURE 29
# FOURIER KNEE ANGLE RECONSTRUCTION
# ============================================================


print("\nGenerating Fourier reconstruction plot...")



plt.figure(

    figsize=(10,5)

)



plt.plot(

    phase,

    left_cycle,

    label="Left Knee Original"

)



plt.plot(

    phase,

    left_reconstructed,

    linestyle="--",

    label="Left Knee Fourier"

)



plt.plot(

    phase,

    right_cycle,

    label="Right Knee Original"

)



plt.plot(

    phase,

    right_reconstructed,

    linestyle="--",

    label="Right Knee Fourier"

)



plt.xlabel(

    "Normalised Gait Cycle"

)



plt.ylabel(

    "Knee Angle (degrees)"

)



plt.title(

    "Fourier Series Reconstruction of Knee Joint Motion"

)



plt.legend()



plt.grid(True)



plt.tight_layout()





fig29 = os.path.join(

    FIGURE_DIR,

    "Fig29_Knee_Fourier_Reconstruction.png"

)



plt.savefig(

    fig29,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved:",

    fig29

)





# ============================================================
# FIGURE 30
# HARMONIC CONTRIBUTION
# ============================================================


print("\nGenerating harmonic contribution plot...")



harmonics = coeff_df["Harmonic"]



left_amplitude = np.sqrt(

    coeff_df["Left_a_n"]**2

    +

    coeff_df["Left_b_n"]**2

)



right_amplitude = np.sqrt(

    coeff_df["Right_a_n"]**2

    +

    coeff_df["Right_b_n"]**2

)





plt.figure(

    figsize=(10,5)

)



plt.plot(

    harmonics,

    left_amplitude,

    marker="o",

    label="Left Knee"

)



plt.plot(

    harmonics,

    right_amplitude,

    marker="o",

    label="Right Knee"

)



plt.xlabel(

    "Harmonic Number"

)



plt.ylabel(

    "Amplitude"

)



plt.title(

    "Fourier Harmonic Contribution to Gait Motion"

)



plt.legend()



plt.grid(True)



plt.tight_layout()





fig30 = os.path.join(

    FIGURE_DIR,

    "Fig30_Fourier_Harmonic_Contribution.png"

)



plt.savefig(

    fig30,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved:",

    fig30

)





# ============================================================
# FINAL MESSAGE
# ============================================================


print("\n====================================")

print("FOURIER GAIT MODEL COMPLETE")

print("====================================")



print("""

Generated CSV:

1. fourier_coefficients.csv

2. fourier_reconstruction.csv



Generated Figures:

3. Fig29_Knee_Fourier_Reconstruction.png

4. Fig30_Fourier_Harmonic_Contribution.png


""")



print("CSV Location:")

print(CSV_DIR)



print("\nFigure Location:")

print(FIGURE_DIR)
