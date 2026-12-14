# ============================================================
# 17_generate_chapter4_dataset.py
# CHAPTER 4 - GAIT CLUSTERING DATASET GENERATION
#
# Creates machine learning dataset from Chapter 3 outputs
# ============================================================


import os
import pandas as pd
import numpy as np


print("\n====================================")
print("CHAPTER 4 DATASET GENERATION")
print("====================================\n")


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

# Main analysis outputs
BASE_ANALYSIS = (
    r"C:\Users\vicky\Gait_Analysis_Project\analysis_v2\outputs"
)


# Chapter 3 final outputs
BASE_CH3 = (
    r"C:\Users\vicky\Gait_Analysis_Project"
    r"\output\chapter3_results\csv\chapter-3"
)


# Chapter 4 output
OUTPUT_DIR = (
    r"C:\Users\vicky\Gait_Analysis_Project"
    r"\output\chapter4_results"
)


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


print("Output folder:")
print(OUTPUT_DIR)


# ------------------------------------------------------------
# CSV LOADER
# ------------------------------------------------------------

def load_csv(path):

    if os.path.exists(path):

        print("Loaded:")
        print(path)

        return pd.read_csv(path)

    else:

        print("Missing:")
        print(path)

        return None



# ------------------------------------------------------------
# LOAD JOINT KINEMATICS
# ------------------------------------------------------------


joint_angles = load_csv(
    os.path.join(
        BASE_ANALYSIS,
        "joint_kinematics",
        "joint_angles_per_frame.csv"
    )
)


joint_summary = load_csv(
    os.path.join(
        BASE_ANALYSIS,
        "joint_kinematics",
        "joint_kinematics_summary.csv"
    )
)


joint_statistics = load_csv(
    os.path.join(
        BASE_ANALYSIS,
        "joint_kinematics",
        "kinematic_statistics.csv"
    )
)



# ------------------------------------------------------------
# LOAD KINEMATIC VELOCITY AND ACCELERATION
# ------------------------------------------------------------


kinematic_data = load_csv(
    os.path.join(
        BASE_CH3,
        "kinematic_parameters",
        "kinematic_velocity_acceleration_per_frame.csv"
    )
)



# ------------------------------------------------------------
# LOAD CENTRE OF MASS
# ------------------------------------------------------------


com_data = load_csv(
    os.path.join(
        BASE_CH3,
        "com_estimation",
        "com_trajectory.csv"
    )
)



# ------------------------------------------------------------
# LOAD ANGULAR MOMENTUM
# ------------------------------------------------------------


angular_momentum = load_csv(
    os.path.join(
        BASE_CH3,
        "angular_momentum",
        "angular_momentum_results.csv"
    )
)



# ------------------------------------------------------------
# LOAD NUMERICAL INTEGRATION
# ------------------------------------------------------------


integration_data = load_csv(
    os.path.join(
        BASE_CH3,
        "numerical_integration",
        "numerical_integration_results.csv"
    )
)



# ------------------------------------------------------------
# LOAD FOURIER FEATURES
# ------------------------------------------------------------


fourier_data = load_csv(
    os.path.join(
        BASE_CH3,
        "fourier_model",
        "fourier_coefficients.csv"
    )
)



# ------------------------------------------------------------
# LOAD POLYNOMIAL FIT FEATURES
# ------------------------------------------------------------


polynomial_data = load_csv(
    os.path.join(
        BASE_CH3,
        "polynomial_fit",
        "polynomial_error_summary.csv"
    )
)



# ------------------------------------------------------------
# LOAD ROTATION FEATURES
# ------------------------------------------------------------


rotation_data = load_csv(
    os.path.join(
        BASE_CH3,
        "rotation_matrices",
        "segment_orientation_summary.csv"
    )
)



print("\n====================================")
print("ALL FILES LOADED")
print("====================================")

# ============================================================
# FEATURE EXTRACTION FOR CHAPTER 4 CLUSTERING
# ============================================================


print("\nExtracting gait features...")


features = {}



# ------------------------------------------------------------
# JOINT KINEMATICS FEATURES
# Chapter 3.4:
# ROM of Knee, Hip, Ankle
# ------------------------------------------------------------


if joint_angles is not None:


    angle_columns = [

        "left_knee_angle",
        "right_knee_angle",

        "left_hip_angle",
        "right_hip_angle",

        "left_ankle_angle",
        "right_ankle_angle"

    ]


    for col in angle_columns:


        if col in joint_angles.columns:


            features[col + "_ROM"] = (

                joint_angles[col].max()
                -
                joint_angles[col].min()

            )



    # Mean joint angles

    for col in angle_columns:


        if col in joint_angles.columns:

            features[
                col + "_Mean"
            ] = joint_angles[col].mean()



# ------------------------------------------------------------
# KINEMATIC VELOCITY FEATURES
# Chapter 3.4
# ------------------------------------------------------------


if kinematic_data is not None:


    velocity_columns = [

        c for c in kinematic_data.columns
        if "velocity" in c.lower()

    ]


    acceleration_columns = [

        c for c in kinematic_data.columns
        if "acceleration" in c.lower()

    ]


    # Peak angular velocity

    for col in velocity_columns:


        features[
            "Peak_" + col
        ] = (

            kinematic_data[col]
            .abs()
            .max()

        )



    # Peak acceleration

    for col in acceleration_columns:


        features[
            "Peak_" + col
        ] = (

            kinematic_data[col]
            .abs()
            .max()

        )



# ------------------------------------------------------------
# CENTRE OF MASS FEATURES
# Chapter 3.5
# ------------------------------------------------------------


if com_data is not None:


    com_columns = [

        c for c in com_data.columns
        if "com" in c.lower()
        or "_x" in c.lower()
        or "_y" in c.lower()
        or "_z" in c.lower()

    ]


    for col in com_columns:


        features[
            "CoM_" + col
        ] = com_data[col].std()



    if "time" in com_data.columns:


        displacement = np.sqrt(

            np.diff(
                com_data[com_columns[0]]
            )**2

        )


        features[
            "CoM_Total_Displacement"
        ] = displacement.sum()



# ------------------------------------------------------------
# ANGULAR MOMENTUM FEATURES
# Chapter 3.5
# ------------------------------------------------------------


if angular_momentum is not None:


    numeric_cols = (

        angular_momentum
        .select_dtypes(
            include=np.number
        )
        .columns

    )


    for col in numeric_cols:


        features[
            "AngularMomentum_" + col
        ] = (

            angular_momentum[col]
            .mean()

        )



# ------------------------------------------------------------
# NUMERICAL INTEGRATION FEATURES
# Chapter 3.5
# ------------------------------------------------------------


if integration_data is not None:


    numeric_cols = (

        integration_data
        .select_dtypes(
            include=np.number
        )
        .columns

    )


    for col in numeric_cols:


        features[
            "Integration_" + col
        ] = (

            integration_data[col]
            .mean()

        )



# ------------------------------------------------------------
# FOURIER FEATURES
# Chapter 3.5
# Fourier gait representation
# ------------------------------------------------------------


if fourier_data is not None:


    numeric_cols = (

        fourier_data
        .select_dtypes(
            include=np.number
        )
        .columns

    )


    for col in numeric_cols:


        features[
            "Fourier_" + col
        ] = fourier_data[col].mean()



# ------------------------------------------------------------
# POLYNOMIAL FIT FEATURES
# Chapter 3.5
# ------------------------------------------------------------


if polynomial_data is not None:


    numeric_cols = (

        polynomial_data
        .select_dtypes(
            include=np.number
        )
        .columns

    )


    for col in numeric_cols:


        features[
            "Polynomial_" + col
        ] = (

            polynomial_data[col]
            .mean()

        )



# ------------------------------------------------------------
# ROTATION MATRIX FEATURES
# Chapter 3.5
# ------------------------------------------------------------


if rotation_data is not None:


    numeric_cols = (

        rotation_data
        .select_dtypes(
            include=np.number
        )
        .columns

    )


    for col in numeric_cols:


        features[
            "Rotation_" + col
        ] = (

            rotation_data[col]
            .mean()

        )



# ------------------------------------------------------------
# CREATE DATAFRAME
# ------------------------------------------------------------


chapter4_dataset = pd.DataFrame(
    [features]
)



print("\nFeature extraction complete")

print(
    "Number of features:",
    len(chapter4_dataset.columns)
)



print("\nDataset preview:")

print(
    chapter4_dataset.head()
)

# ============================================================
# DATA CLEANING AND SAVING CHAPTER 4 DATASET
# ============================================================


print("\n====================================")
print("FINALISING CHAPTER 4 DATASET")
print("====================================")


# ------------------------------------------------------------
# HANDLE MISSING VALUES
# ------------------------------------------------------------


print("\nChecking missing values...")

missing_report = (
    chapter4_dataset
    .isnull()
    .sum()
    .reset_index()
)


missing_report.columns = [

    "Feature",
    "Missing_Count"

]


missing_report.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "missing_values_report.csv"
    ),

    index=False

)


print("Missing value report saved")



# ------------------------------------------------------------
# REPLACE MISSING VALUES
# ------------------------------------------------------------


for col in chapter4_dataset.columns:


    if chapter4_dataset[col].isnull().any():


        chapter4_dataset[col] = (

            chapter4_dataset[col]
            .fillna(
                chapter4_dataset[col]
                .mean()
            )

        )



# ------------------------------------------------------------
# REMOVE INFINITE VALUES
# ------------------------------------------------------------


chapter4_dataset.replace(

    [np.inf, -np.inf],

    np.nan,

    inplace=True

)


chapter4_dataset.fillna(

    0,

    inplace=True

)



# ------------------------------------------------------------
# FEATURE SUMMARY
# ------------------------------------------------------------


feature_summary = (

    chapter4_dataset
    .describe()
    .transpose()

)


feature_summary.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "feature_summary.csv"
    )

)



# ------------------------------------------------------------
# SAVE FINAL DATASET
# ------------------------------------------------------------


dataset_path = os.path.join(

    OUTPUT_DIR,

    "chapter4_clustering_dataset.csv"

)



chapter4_dataset.to_csv(

    dataset_path,

    index=False

)



print("\n====================================")
print("CHAPTER 4 DATASET COMPLETE")
print("====================================")


print("\nSaved files:")


print(
    dataset_path
)


print(
    os.path.join(
        OUTPUT_DIR,
        "feature_summary.csv"
    )
)


print(
    os.path.join(
        OUTPUT_DIR,
        "missing_values_report.csv"
    )
)



print("\nDataset shape:")

print(

    chapter4_dataset.shape

)


print("\nFirst rows:")

print(

    chapter4_dataset.head()

)