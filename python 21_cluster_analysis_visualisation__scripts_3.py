# ============================================================
# CHAPTER 4 - CLUSTER ANALYSIS VISUALISATION
# ============================================================

import os
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================


BASE_DIR = r"C:\Users\vicky\Gait_Analysis_Project"


INPUT_FILE = os.path.join(
    BASE_DIR,
    "output",
    "chapter4_results",
    "gait_clusters.csv"
)


OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "output",
    "chapter4_results"
)


FIGURE_DIR = os.path.join(
    OUTPUT_DIR,
    "figures"
)


os.makedirs(
    FIGURE_DIR,
    exist_ok=True
)



# ============================================================
# LOAD DATA
# ============================================================


print("\n")
print("="*60)
print("CHAPTER 4 CLUSTER ANALYSIS")
print("="*60)



print("\nLoading cluster dataset...")


data = pd.read_csv(
    INPUT_FILE
)



print(
    "Dataset shape:",
    data.shape
)


print(
    data.head()
)



# ============================================================
# CHECK CLUSTERS
# ============================================================


print("\nCluster distribution:")


print(
    data["cluster"].value_counts()
)



# ============================================================
# NUMERICAL FEATURES ONLY
# ============================================================


numeric_data = data.select_dtypes(
    include=np.number
)



features = numeric_data.drop(
    columns=[
        "cluster"
    ],
    errors="ignore"
)



print("\nFeatures used:")

print(
    features.columns.tolist()
)
# ============================================================
# CLUSTER STATISTICS
# ============================================================


print("\nCalculating cluster statistics...")


cluster_statistics = data.groupby(
    "cluster"
).mean(
    numeric_only=True
)



print(
    cluster_statistics
)



# Save cluster statistics


statistics_file = os.path.join(

    OUTPUT_DIR,

    "cluster_interpretation.csv"

)


cluster_statistics.to_csv(

    statistics_file

)



print(

    "Saved:",

    statistics_file

)



# ============================================================
# CLUSTER SIZE DISTRIBUTION
# ============================================================


cluster_counts = data[
    "cluster"
].value_counts().sort_index()



plt.figure(
    figsize=(7,5)
)



plt.bar(

    cluster_counts.index,

    cluster_counts.values

)



plt.xlabel(
    "Cluster"
)


plt.ylabel(
    "Number of Videos"
)


plt.title(
    "Gait Cluster Distribution"
)


plt.grid()



distribution_file = os.path.join(

    FIGURE_DIR,

    "cluster_distribution.png"

)



plt.savefig(

    distribution_file,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved:",

    distribution_file

)



# ============================================================
# FEATURE COMPARISON
# ============================================================


print("\nCreating feature comparison plot...")


# Select important gait parameters

selected_features = [

    "left_knee_mean",

    "right_knee_mean",

    "left_knee_std",

    "right_knee_std",

    "left_knee_velocity_mean",

    "right_knee_velocity_mean",

    "mean_step_width",

    "std_step_width",

    "com_x_mean",

    "com_y_mean"

]



# Keep only available columns

selected_features = [

    x for x in selected_features

    if x in data.columns

]



cluster_means = data.groupby(
    "cluster"
)[selected_features].mean()



# Plot


plt.figure(
    figsize=(12,6)
)



cluster_means.T.plot(
    kind="bar"
)



plt.xlabel(
    "Gait Parameters"
)


plt.ylabel(
    "Mean Value"
)


plt.title(
    "Comparison of Gait Features Between Clusters"
)


plt.xticks(
    rotation=45,
    ha="right"
)


plt.grid()



comparison_file = os.path.join(

    FIGURE_DIR,

    "cluster_feature_comparison.png"

)



plt.savefig(

    comparison_file,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved:",

    comparison_file

)
# ============================================================
# RADAR CHART FOR CLUSTER COMPARISON
# ============================================================

print("\nCreating radar chart...")


from math import pi



# Select important parameters for radar chart

radar_features = [

    "left_knee_mean",

    "right_knee_mean",

    "left_knee_velocity_mean",

    "right_knee_velocity_mean",

    "mean_step_width",

    "com_x_mean",

    "com_y_mean"

]



radar_features = [

    f for f in radar_features

    if f in data.columns

]



radar_data = data.groupby(
    "cluster"
)[radar_features].mean()



# Normalise values 0-1

radar_normalized = (

    radar_data - radar_data.min()

) / (

    radar_data.max() - radar_data.min()

)



# Radar setup

labels = radar_normalized.columns.tolist()

num_vars = len(labels)



angles = [

    n / float(num_vars) * 2 * pi

    for n in range(num_vars)

]



angles += angles[:1]



plt.figure(
    figsize=(8,8)
)


ax = plt.subplot(
    111,
    polar=True
)



for cluster in radar_normalized.index:


    values = radar_normalized.loc[
        cluster
    ].tolist()


    values += values[:1]


    ax.plot(

        angles,

        values,

        linewidth=2,

        label=f"Cluster {cluster}"

    )


    ax.fill(

        angles,

        values,

        alpha=0.15

    )



ax.set_xticks(
    angles[:-1]
)


ax.set_xticklabels(
    labels,
    fontsize=8
)



plt.title(
    "Gait Feature Comparison Between Clusters"
)


plt.legend(
    loc="upper right",
    bbox_to_anchor=(1.3,1.1)
)



radar_file = os.path.join(

    FIGURE_DIR,

    "cluster_radar_chart.png"

)



plt.savefig(

    radar_file,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved:",

    radar_file

)



# ============================================================
# CLUSTER SUMMARY REPORT
# ============================================================


print("\nGenerating final cluster report...")


cluster_report = pd.DataFrame()



cluster_report["number_of_samples"] = (

    data.groupby("cluster")
    .size()

)



for column in radar_features:


    cluster_report[column+"_mean"] = (

        data.groupby("cluster")[column]
        .mean()

    )



report_file = os.path.join(

    OUTPUT_DIR,

    "final_cluster_report.csv"

)



cluster_report.to_csv(

    report_file

)



print(

    "Saved:",

    report_file

)



# ============================================================
# COMPLETION
# ============================================================


print("\n")
print("="*60)
print("CHAPTER 4 CLUSTER ANALYSIS COMPLETE")
print("="*60)


print(
    "\nGenerated files:"
)


print(
    "cluster_interpretation.csv"
)


print(
    "final_cluster_report.csv"
)


print(
    "cluster_distribution.png"
)


print(
    "cluster_feature_comparison.png"
)


print(
    "cluster_radar_chart.png"
)


print("\nDONE")