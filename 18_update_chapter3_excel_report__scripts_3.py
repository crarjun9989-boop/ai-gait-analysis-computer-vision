# ============================================================
# 18_update_chapter3_excel_report.py
# Update Chapter 3 Excel Report
# Adds Peak ROM, Velocity and Acceleration Results
# ============================================================


import os
import pandas as pd


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------


BASE_DIR = r"C:\Users\vicky\Gait_Analysis_Project"


RESULT_DIR = (
    r"C:\Users\vicky\Gait_Analysis_Project"
    r"\output\chapter3_results"
)


PEAK_DIR = os.path.join(
    RESULT_DIR,
    "peak_analysis"
)


EXCEL_FILE = os.path.join(
    RESULT_DIR,
    "Chapter3_Gait_Analysis_Results.xlsx"
)



print("\n===================================")
print("CHAPTER 3 EXCEL UPDATE")
print("===================================")



# ------------------------------------------------------------
# LOAD PEAK ANALYSIS FILES
# ------------------------------------------------------------


print("\nLoading peak analysis results...")


rom_file = os.path.join(
    PEAK_DIR,
    "range_of_motion.csv"
)


velocity_file = os.path.join(
    PEAK_DIR,
    "peak_angular_velocity.csv"
)


acc_file = os.path.join(
    PEAK_DIR,
    "peak_acceleration.csv"
)



rom_df = pd.read_csv(
    rom_file
)


velocity_df = pd.read_csv(
    velocity_file
)


acc_df = pd.read_csv(
    acc_file
)



print("ROM loaded:", rom_df.shape)

print(
    "Velocity loaded:",
    velocity_df.shape
)

print(
    "Acceleration loaded:",
    acc_df.shape
)
# ------------------------------------------------------------
# UPDATE EXCEL REPORT
# ------------------------------------------------------------


print("\nUpdating Excel workbook...")


# If workbook exists, append new sheets
if os.path.exists(EXCEL_FILE):

    with pd.ExcelWriter(
        EXCEL_FILE,
        engine="openpyxl",
        mode="a",
        if_sheet_exists="replace"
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


else:

    print(
        "Existing Chapter 3 Excel file not found."
    )

    print(
        "Creating a new workbook..."
    )


    with pd.ExcelWriter(
        EXCEL_FILE,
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



# ------------------------------------------------------------
# FINAL MESSAGE
# ------------------------------------------------------------


print("\n===================================")
print("CHAPTER 3 EXCEL UPDATE COMPLETED")
print("===================================")


print("\nUpdated file:")

print(EXCEL_FILE)


print("\nAdded sheets:")

print("- Range_of_Motion")
print("- Peak_Angular_Velocity")
print("- Peak_Acceleration")