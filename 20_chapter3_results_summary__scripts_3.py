# ============================================================
# 20_chapter3_results_summary.py
# Chapter 3 Automated Results Summary Generator
# ============================================================


import os
import pandas as pd



# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------


BASE_DIR = r"C:\Users\vicky\Gait_Analysis_Project"


PEAK_DIR = (
    r"C:\Users\vicky\Gait_Analysis_Project"
    r"\output\chapter3_results\peak_analysis"
)


OUTPUT_DIR = (
    r"C:\Users\vicky\Gait_Analysis_Project"
    r"\output\chapter3_results\final_summary"
)


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)



print("\n===================================")
print("CHAPTER 3 RESULTS SUMMARY")
print("===================================")



# ------------------------------------------------------------
# LOAD RESULTS
# ------------------------------------------------------------


print("\nLoading kinematic results...")


rom_df = pd.read_csv(
    os.path.join(
        PEAK_DIR,
        "range_of_motion.csv"
    )
)


velocity_df = pd.read_csv(
    os.path.join(
        PEAK_DIR,
        "peak_angular_velocity.csv"
    )
)


acc_df = pd.read_csv(
    os.path.join(
        PEAK_DIR,
        "peak_acceleration.csv"
    )
)



print("ROM:", rom_df.shape)

print("Velocity:", velocity_df.shape)

print("Acceleration:", acc_df.shape)



# ------------------------------------------------------------
# STATISTICAL SUMMARY
# ------------------------------------------------------------


summary = pd.DataFrame(
    {
        "Parameter":
        [
            "Maximum ROM",
            "Mean ROM",
            "Maximum Angular Velocity",
            "Mean Angular Velocity",
            "Maximum Acceleration",
            "Mean Acceleration"
        ],

        "Value":
        [
            rom_df["Range of Motion (deg)"].max(),
            rom_df["Range of Motion (deg)"].mean(),

            velocity_df[
                "Peak Angular Velocity (deg/s)"
            ].max(),

            velocity_df[
                "Peak Angular Velocity (deg/s)"
            ].mean(),

            acc_df[
                "Peak Acceleration (deg/s2)"
            ].max(),

            acc_df[
                "Peak Acceleration (deg/s2)"
            ].mean()
        ]
    }
)



summary_file = os.path.join(
    OUTPUT_DIR,
    "Chapter3_Kinematic_Statistics.csv"
)


summary.to_csv(
    summary_file,
    index=False
)


print(
    "Statistics saved:",
    summary_file
)
# ------------------------------------------------------------
# CREATE EXCEL SUMMARY REPORT
# ------------------------------------------------------------


print("\nCreating Excel summary...")


excel_file = os.path.join(
    OUTPUT_DIR,
    "Chapter3_Kinematic_Results_Summary.xlsx"
)


with pd.ExcelWriter(
    excel_file,
    engine="openpyxl"
) as writer:


    rom_df.to_excel(
        writer,
        sheet_name="Range_of_Motion",
        index=False
    )


    velocity_df.to_excel(
        writer,
        sheet_name="Peak_Angular_Velocity",
        index=False
    )


    acc_df.to_excel(
        writer,
        sheet_name="Peak_Acceleration",
        index=False
    )


    summary.to_excel(
        writer,
        sheet_name="Statistics_Summary",
        index=False
    )



print(
    "Excel saved:",
    excel_file
)



# ------------------------------------------------------------
# CREATE DISSERTATION RESULTS TEXT
# ------------------------------------------------------------


print("\nGenerating Chapter 3 text draft...")


max_rom_joint = rom_df.loc[
    rom_df[
        "Range of Motion (deg)"
    ].idxmax(),
    "Joint"
]


max_rom_value = rom_df[
    "Range of Motion (deg)"
].max()



max_velocity_joint = velocity_df.loc[
    velocity_df[
        "Peak Angular Velocity (deg/s)"
    ].idxmax(),
    "Joint"
]


max_velocity_value = velocity_df[
    "Peak Angular Velocity (deg/s)"
].max()



max_acc_joint = acc_df.loc[
    acc_df[
        "Peak Acceleration (deg/s2)"
    ].idxmax(),
    "Joint"
]


max_acc_value = acc_df[
    "Peak Acceleration (deg/s2)"
].max()



results_text = f"""
CHAPTER 3.4 KINEMATIC PARAMETER ANALYSIS
----------------------------------------

Joint Range of Motion Analysis:

The calculated joint kinematic parameters demonstrated
variation in lower-limb joint movements during gait.

The joint with the highest observed range of motion was
{max_rom_joint}, with a maximum ROM of
{max_rom_value:.2f} degrees.


Peak Angular Velocity Analysis:

The maximum angular velocity occurred at
{max_velocity_joint}, reaching
{max_velocity_value:.2f} degrees per second.

This indicates the joint experienced the highest rotational
movement demand during the gait cycle.


Peak Angular Acceleration Analysis:

The highest angular acceleration was observed at
{max_acc_joint}, with a peak value of
{max_acc_value:.2f} degrees per second squared.

These results describe the dynamic characteristics of
lower-limb movement throughout walking.


Overall Summary:

The extracted kinematic parameters provide quantitative
evidence of joint motion behaviour, movement velocity,
and acceleration patterns during gait.
These measurements contribute to the biomechanical
characterisation of gait performance.
"""



text_file = os.path.join(
    OUTPUT_DIR,
    "Chapter3_Results_Text_Draft.txt"
)



with open(
    text_file,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        results_text
    )



print(
    "Text draft saved:",
    text_file
)



# ------------------------------------------------------------
# FINAL MESSAGE
# ------------------------------------------------------------


print("\n===================================")
print("CHAPTER 3 SUMMARY COMPLETED")
print("===================================")


print("\nOutput folder:")

print(OUTPUT_DIR)


print("\nGenerated files:")


for file in os.listdir(OUTPUT_DIR):

    print("-", file)
    