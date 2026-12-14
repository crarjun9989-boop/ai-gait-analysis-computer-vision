# ============================================================
# 16_chapter3_final_report.py
#
# FINAL CHAPTER 3 GAIT ANALYSIS REPORT GENERATOR
#
# Combines:
# Temporal
# Spatial
# Kinematic
# Mathematical Modelling
#
# Creates:
# Excel report
# CSV summary
# Final figures
# ============================================================


import os
import pandas as pd
import numpy as np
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





BASE_CSV = os.path.join(

    PROJECT_DIR,

    "output",

    "csv",

    "chapter-3"

)





OUTPUT_DIR = os.path.join(

    PROJECT_DIR,

    "output",

    "chapter3_results"

)



FIGURE_DIR = os.path.join(

    PROJECT_DIR,

    "output",

    "figures",

    "chapter-3",

    "final_summary"

)





os.makedirs(

    OUTPUT_DIR,

    exist_ok=True

)



os.makedirs(

    FIGURE_DIR,

    exist_ok=True

)





print("\n====================================")

print("FINAL CHAPTER 3 REPORT GENERATION")

print("====================================\n")





# ============================================================
# FUNCTION TO LOAD CSV SAFELY
# ============================================================


def load_csv(path):


    if os.path.exists(path):

        print(

            "Loaded:",

            path

        )

        return pd.read_csv(path)


    else:

        print(

            "Missing:",

            path

        )

        return pd.DataFrame()
# ============================================================
# LOAD ALL CHAPTER 3 RESULTS
# ============================================================


print("\nLoading Chapter 3 datasets...\n")



# ------------------------------------------------------------
# TEMPORAL PARAMETERS
# ------------------------------------------------------------


temporal = load_csv(

    os.path.join(

        BASE_CSV,

        "temporal_parameters",

        "temporal_gait_parameters.csv"

    )

)





# ------------------------------------------------------------
# SPATIAL PARAMETERS
# ------------------------------------------------------------


spatial = load_csv(

    os.path.join(

        BASE_CSV,

        "spatial_parameters",

        "spatial_gait_parameters.csv"

    )

)





# ------------------------------------------------------------
# JOINT KINEMATICS
# ------------------------------------------------------------


kinematics = load_csv(

    os.path.join(

        BASE_CSV,

        "joint_kinematics",

        "kinematic_statistics.csv"

    )

)





# ------------------------------------------------------------
# ANGULAR VELOCITY / ACCELERATION
# ------------------------------------------------------------


angular = load_csv(

    os.path.join(

        BASE_CSV,

        "angular_velocity",

        "angular_velocity_acceleration_summary.csv"

    )

)





# ------------------------------------------------------------
# NUMERICAL INTEGRATION
# ------------------------------------------------------------


integration = load_csv(

    os.path.join(

        BASE_CSV,

        "numerical_integration",

        "integration_summary.csv"

    )

)





# ------------------------------------------------------------
# CENTRE OF MASS
# ------------------------------------------------------------


com = load_csv(

    os.path.join(

        BASE_CSV,

        "com_estimation",

        "com_summary.csv"

    )

)





# ------------------------------------------------------------
# ANGULAR MOMENTUM
# ------------------------------------------------------------


momentum = load_csv(

    os.path.join(

        BASE_CSV,

        "angular_momentum",

        "angular_momentum_summary.csv"

    )

)





# ------------------------------------------------------------
# FOURIER MODEL
# ------------------------------------------------------------


fourier = load_csv(

    os.path.join(

        BASE_CSV,

        "fourier_model",

        "fourier_coefficients.csv"

    )

)





# ------------------------------------------------------------
# POLYNOMIAL FIT
# ------------------------------------------------------------


polynomial = load_csv(

    os.path.join(

        BASE_CSV,

        "polynomial_fit",

        "polynomial_error_summary.csv"

    )

)





print("\nAll datasets loaded")





# ============================================================
# CREATE EXCEL REPORT
# ============================================================


excel_file = os.path.join(

    OUTPUT_DIR,

    "Chapter3_Gait_Analysis_Results.xlsx"

)





print("\nCreating Excel report...")





with pd.ExcelWriter(

    excel_file,

    engine="openpyxl"

) as writer:


    temporal.to_excel(

        writer,

        sheet_name="Temporal Parameters",

        index=False

    )


    spatial.to_excel(

        writer,

        sheet_name="Spatial Parameters",

        index=False

    )


    kinematics.to_excel(

        writer,

        sheet_name="Joint Kinematics",

        index=False

    )


    angular.to_excel(

        writer,

        sheet_name="Angular Velocity",

        index=False

    )


    integration.to_excel(

        writer,

        sheet_name="Integration",

        index=False

    )


    com.to_excel(

        writer,

        sheet_name="Centre of Mass",

        index=False

    )


    momentum.to_excel(

        writer,

        sheet_name="Angular Momentum",

        index=False

    )


    fourier.to_excel(

        writer,

        sheet_name="Fourier Model",

        index=False

    )


    polynomial.to_excel(

        writer,

        sheet_name="Polynomial Fit",

        index=False

    )





print(

    "Excel saved:",

    excel_file

)
# ============================================================
# CREATE FINAL SUMMARY CSV
# ============================================================


print("\nCreating final parameter summary...")



summary_rows = []





def add_summary(

        category,

        dataframe

):


    if not dataframe.empty:


        for _, row in dataframe.iterrows():


            summary_rows.append({


                "Category":

                category,


                **row.to_dict()


            })





add_summary(

    "Temporal",

    temporal

)



add_summary(

    "Spatial",

    spatial

)



add_summary(

    "Joint Kinematics",

    kinematics

)



add_summary(

    "Angular Velocity Acceleration",

    angular

)



add_summary(

    "Numerical Integration",

    integration

)



add_summary(

    "Centre of Mass",

    com

)



add_summary(

    "Angular Momentum",

    momentum

)



add_summary(

    "Fourier Model",

    fourier

)



add_summary(

    "Polynomial Fit",

    polynomial

)





summary_df = pd.DataFrame(

    summary_rows

)





summary_file = os.path.join(

    OUTPUT_DIR,

    "chapter3_gait_parameter_summary.csv"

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
# FIGURE 33
# OVERALL GAIT PARAMETER SUMMARY
# ============================================================


print("\nGenerating final figures...")



if not spatial.empty:


    plt.figure(

        figsize=(10,5)

    )


    numeric_columns = spatial.select_dtypes(

        include=np.number

    ).columns



    values = spatial[numeric_columns].mean()



    plt.bar(

        values.index,

        values.values

    )



    plt.xticks(

        rotation=45,

        ha="right"

    )


    plt.ylabel(

        "Average Value"

    )


    plt.title(

        "Overall Spatial Gait Parameter Summary"

    )


    plt.tight_layout()



    fig33 = os.path.join(

        FIGURE_DIR,

        "Fig33_Gait_Parameter_Summary.png"

    )



    plt.savefig(

        fig33,

        dpi=300,

        bbox_inches="tight"

    )



    plt.close()



    print(

        "Saved:",

        fig33

    )





# ============================================================
# FIGURE 34
# LEFT RIGHT SYMMETRY
# ============================================================



plt.figure(

    figsize=(8,5)

)



symmetry_values = {



    "Knee":

    100

    *

    abs(

        np.mean(

            kinematics.filter(

                like="Left"

            ).values

        )

        -

        np.mean(

            kinematics.filter(

                like="Right"

            ).values

        )

    )


}





plt.bar(

    symmetry_values.keys(),

    symmetry_values.values()

)



plt.ylabel(

    "Difference"

)



plt.title(

    "Left-Right Gait Symmetry Comparison"

)



plt.tight_layout()



fig34 = os.path.join(

    FIGURE_DIR,

    "Fig34_Left_Right_Symmetry.png"

)



plt.savefig(

    fig34,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved:",

    fig34

)





# ============================================================
# FIGURE 35
# GAIT MODELLING PIPELINE
# ============================================================



plt.figure(

    figsize=(10,2)

)



plt.axis("off")





pipeline = (

    "Video Pose Estimation\n"

    "↓\n"

    "Temporal + Spatial Parameters\n"

    "↓\n"

    "Joint Kinematics\n"

    "↓\n"

    "Velocity & Acceleration\n"

    "↓\n"

    "CoM + Angular Momentum\n"

    "↓\n"

    "Fourier + Polynomial Modelling"

)





plt.text(

    0.5,

    0.5,

    pipeline,

    ha="center",

    va="center",

    fontsize=12

)



plt.title(

    "Complete Data-Driven Gait Modelling Framework"

)



fig35 = os.path.join(

    FIGURE_DIR,

    "Fig35_Gait_Modelling_Framework.png"

)



plt.savefig(

    fig35,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved:",

    fig35

)





# ============================================================
# FINAL MESSAGE
# ============================================================


print("\n====================================")

print("CHAPTER 3 FINAL REPORT COMPLETE")

print("====================================")



print("""

Generated:

Excel:

Chapter3_Gait_Analysis_Results.xlsx


CSV:

chapter3_gait_parameter_summary.csv


Figures:

Fig33_Gait_Parameter_Summary.png

Fig34_Left_Right_Symmetry.png

Fig35_Gait_Modelling_Framework.png


""")



print("Output Folder:")

print(OUTPUT_DIR)



print("\nFigure Folder:")

print(FIGURE_DIR)
