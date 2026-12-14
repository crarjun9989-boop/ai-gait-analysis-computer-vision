"""
===========================================================================
24_advanced_clustering_analysis.py

CHAPTER 4
ADVANCED CLUSTERING ANALYSIS OF HUMAN GAIT

Dataset:
Chapter4_Final_Gait_Dataset.csv

Algorithms:
1. K-Means
2. Hierarchical Clustering
3. DBSCAN
4. Gaussian Mixture Model

Visualisations:
• PCA
• Elbow Method
• Silhouette Analysis
• Correlation Matrix
• Cluster Comparison

Outputs:
output/chapter4_results/clustering/

Author : Arjun
===========================================================================

"""

# ==========================================================================
# IMPORT LIBRARIES
# ==========================================================================

import os
import warnings

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

plt.rcParams["figure.figsize"] = (10,6)

print("="*70)
print("CHAPTER 4")
print("ADVANCED CLUSTERING ANALYSIS")
print("="*70)

# ==========================================================================
# PROJECT PATHS
# ==========================================================================

PROJECT_PATH = r"C:\Users\vicky\Gait_Analysis_Project"

INPUT_DATASET = os.path.join(

    PROJECT_PATH,

    "output",

    "chapter4_results",

    "Chapter4_Final_Gait_Dataset.csv"

)

OUTPUT_FOLDER = os.path.join(

    PROJECT_PATH,

    "output",

    "chapter4_results",

    "clustering"

)

CSV_FOLDER = os.path.join(

    OUTPUT_FOLDER,

    "csv"

)

FIGURE_FOLDER = os.path.join(

    OUTPUT_FOLDER,

    "figures"

)

REPORT_FOLDER = os.path.join(

    OUTPUT_FOLDER,

    "reports"

)

MODEL_FOLDER = os.path.join(

    OUTPUT_FOLDER,

    "models"

)

METRIC_FOLDER = os.path.join(

    OUTPUT_FOLDER,

    "metrics"

)

# ==========================================================================
# CREATE OUTPUT FOLDERS
# ==========================================================================

folders = [

    OUTPUT_FOLDER,

    CSV_FOLDER,

    FIGURE_FOLDER,

    REPORT_FOLDER,

    MODEL_FOLDER,

    METRIC_FOLDER

]

for folder in folders:

    os.makedirs(folder, exist_ok=True)

print("\nOutput folders created.")

# ==========================================================================
# LOAD DATASET
# ==========================================================================

print("\nLoading dataset...")

df = pd.read_csv(INPUT_DATASET)

print("Dataset Loaded Successfully")

print("\nRows :", df.shape[0])

print("Columns :", df.shape[1])

print("\nColumn Names")

for col in df.columns:

    print("   ", col)

# ==========================================================================
# DATASET INFORMATION
# ==========================================================================

print("\nDataset Information")

print(df.info())

print("\nFirst Five Records")

print(df.head())

print("\nStatistical Summary")

print(df.describe(include="all"))

# ==========================================================================
# MISSING VALUES
# ==========================================================================

print("\nChecking Missing Values")

missing = df.isnull().sum()

print(missing)

missing.to_csv(

    os.path.join(

        CSV_FOLDER,

        "missing_values.csv"

    )

)

# ==========================================================================
# HANDLE MISSING VALUES
# ==========================================================================

numeric_features = [

    "frames",
    "duration_seconds",

    "left_knee_mean",
    "right_knee_mean",

    "left_knee_std",
    "right_knee_std",

    "left_knee_velocity_mean",
    "right_knee_velocity_mean",

    "left_knee_acceleration_mean",
    "right_knee_acceleration_mean",

    "mean_step_width",
    "std_step_width",

    "com_x_mean",
    "com_y_mean"

]

for col in numeric_features:

    df[col] = df[col].fillna(df[col].median())

categorical_columns = df.select_dtypes(exclude=np.number).columns

for col in categorical_columns:

    df[col] = df[col].fillna("Unknown")

print("\nMissing Values Fixed")

# ==========================================================================
# REMOVE DUPLICATES
# ==========================================================================

before = len(df)

df = df.drop_duplicates()

after = len(df)

print("\nDuplicate Records Removed :", before-after)

# ==========================================================================
# SAVE CLEAN DATASET
# ==========================================================================

clean_dataset = os.path.join(

    CSV_FOLDER,

    "clean_dataset.csv"

)

df.to_csv(

    clean_dataset,

    index=False

)

print("\nClean dataset saved.")

# ==========================================================================
# FEATURE SELECTION
# ==========================================================================

print("\nSelecting Numeric Features")

feature_df = df.select_dtypes(include=np.number)

print("\nNumeric Features")

for feature in feature_df.columns:

    print(feature)

print("\nNumber of Features :", feature_df.shape[1])

feature_df.to_csv(

    os.path.join(

        CSV_FOLDER,

        "selected_features.csv"

    ),

    index=False

)

# ==========================================================================
# STANDARDISATION
# ==========================================================================

print("\nScaling Features...")

# Select only the required gait features
feature_df = df[numeric_features]

print("\nSelected Features for Clustering")

for col in feature_df.columns:
    print(col)

print("\nNumber of Features :", len(feature_df.columns))


# ==========================================================================
# CREATE SCALER
# ==========================================================================

scaler = StandardScaler()


# ==========================================================================
# FIT AND TRANSFORM FEATURES
# ==========================================================================

scaled_df = scaler.fit_transform(
    feature_df
)


# ==========================================================================
# CONVERT BACK TO DATAFRAME
# ==========================================================================

scaled_df = pd.DataFrame(
    scaled_df,
    columns=feature_df.columns
)


# ==========================================================================
# SAVE THE EXACT SCALER FOR NEW VIDEO CLASSIFICATION
# ==========================================================================

joblib.dump(
    scaler,
    os.path.join(
        MODEL_FOLDER,
        "scaler.pkl"
    )
)

print("StandardScaler Saved")


# ==========================================================================
# SAVE SCALED FEATURES
# ==========================================================================

scaled_df.to_csv(

    os.path.join(
        CSV_FOLDER,
        "scaled_features.csv"
    ),

    index=False
)


print("Feature Scaling Completed")# ==========================================================================
# BASIC DATASET REPORT
# ==========================================================================

report = pd.DataFrame({

    "Metric":[

        "Total Samples",

        "Total Features",

        "Numeric Features",

        "Missing Values Remaining"

    ],

    "Value":[

        len(df),

        len(df.columns),

        len(feature_df.columns),

        df.isnull().sum().sum()

    ]

})

report.to_csv(

    os.path.join(

        REPORT_FOLDER,

        "dataset_report.csv"

    ),

    index=False

)

print("\nDataset Report Saved")

print("\nPart 1 Completed Successfully")

print("="*70)
# ==========================================================================
# PART 2
# EXPLORATORY DATA ANALYSIS (EDA)
# CORRELATION ANALYSIS
# PCA
# ==========================================================================

print("\n" + "="*70)
print("PART 2 - EXPLORATORY DATA ANALYSIS")
print("="*70)

from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# ==========================================================================
# FEATURE DISTRIBUTION
# ==========================================================================

print("\nGenerating Feature Distribution Plots...")

for column in feature_df.columns:

    plt.figure(figsize=(8,5))

    plt.hist(
        feature_df[column],
        bins=30,
        edgecolor="black"
    )

    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(

        os.path.join(

            FIGURE_FOLDER,

            f"{column}_distribution.png"

        )

    )

    plt.close()

print("Feature distributions saved.")

# ==========================================================================
# CORRELATION MATRIX
# ==========================================================================

print("\nCalculating Correlation Matrix...")

corr = feature_df.corr()

corr.to_csv(

    os.path.join(

        CSV_FOLDER,

        "correlation_matrix.csv"

    )

)

plt.figure(figsize=(12,10))

plt.imshow(
    corr,
    cmap="coolwarm",
    interpolation="nearest"
)

plt.colorbar()

plt.xticks(
    range(len(corr.columns)),
    corr.columns,
    rotation=90,
    fontsize=8
)

plt.yticks(
    range(len(corr.columns)),
    corr.columns,
    fontsize=8
)

plt.title("Feature Correlation Matrix")

plt.tight_layout()

plt.savefig(

    os.path.join(

        FIGURE_FOLDER,

        "correlation_heatmap.png"

    )

)

plt.close()

print("Correlation heatmap saved.")

# ==========================================================================
# TOP CORRELATED FEATURES
# ==========================================================================

print("\nFinding Highly Correlated Features...")

pairs = []

for i in range(len(corr.columns)):

    for j in range(i+1, len(corr.columns)):

        pairs.append({

            "Feature 1": corr.columns[i],

            "Feature 2": corr.columns[j],

            "Correlation": corr.iloc[i,j]

        })

pairs = pd.DataFrame(pairs)

pairs["Absolute"] = pairs["Correlation"].abs()

pairs = pairs.sort_values(

    "Absolute",

    ascending=False

)

pairs.to_csv(

    os.path.join(

        CSV_FOLDER,

        "top_correlations.csv"

    ),

    index=False

)

print("Top correlations saved.")

# ==========================================================================
# PRINCIPAL COMPONENT ANALYSIS
# ==========================================================================

print("\nPerforming PCA...")

pca = PCA()

principal_components = pca.fit_transform(scaled_df)

explained = pca.explained_variance_ratio_

explained_df = pd.DataFrame({

    "Principal Component":

        np.arange(

            1,

            len(explained)+1

        ),

    "Explained Variance":

        explained,

    "Cumulative Variance":

        np.cumsum(explained)

})

explained_df.to_csv(

    os.path.join(

        CSV_FOLDER,

        "pca_explained_variance.csv"

    ),

    index=False

)

print("PCA completed.")

# ==========================================================================
# EXPLAINED VARIANCE GRAPH
# ==========================================================================

plt.figure(figsize=(10,6))

plt.plot(

    explained_df["Principal Component"],

    explained_df["Cumulative Variance"],

    marker="o"

)

plt.xlabel("Principal Component")

plt.ylabel("Cumulative Explained Variance")

plt.grid(True)

plt.title("PCA Explained Variance")

plt.tight_layout()

plt.savefig(

    os.path.join(

        FIGURE_FOLDER,

        "pca_variance.png"

    )

)

plt.close()

# ==========================================================================
# PCA 2D
# ==========================================================================

print("\nGenerating PCA 2D...")

pca2 = PCA(n_components=2)

components2 = pca2.fit_transform(scaled_df)

pca2_df = pd.DataFrame(

    components2,

    columns=[

        "PC1",

        "PC2"

    ]

)

pca2_df.to_csv(

    os.path.join(

        CSV_FOLDER,

        "pca_2d.csv"

    ),

    index=False

)

plt.figure(figsize=(8,6))

plt.scatter(

    pca2_df["PC1"],

    pca2_df["PC2"],

    s=30

)

plt.xlabel("Principal Component 1")

plt.ylabel("Principal Component 2")

plt.title("PCA 2D Projection")

plt.grid(True)

plt.tight_layout()

plt.savefig(

    os.path.join(

        FIGURE_FOLDER,

        "pca_2d.png"

    )

)

plt.close()

print("PCA 2D completed.")

# ==========================================================================
# PCA 3D
# ==========================================================================

print("\nGenerating PCA 3D...")

from mpl_toolkits.mplot3d import Axes3D

pca3 = PCA(

    n_components=3

)

components3 = pca3.fit_transform(

    scaled_df

)

pca3_df = pd.DataFrame(

    components3,

    columns=[

        "PC1",

        "PC2",

        "PC3"

    ]

)

pca3_df.to_csv(

    os.path.join(

        CSV_FOLDER,

        "pca_3d.csv"

    ),

    index=False

)

fig = plt.figure(

    figsize=(10,8)

)

ax = fig.add_subplot(

    111,

    projection="3d"

)

ax.scatter(

    pca3_df["PC1"],

    pca3_df["PC2"],

    pca3_df["PC3"],

    s=25

)

ax.set_xlabel("PC1")

ax.set_ylabel("PC2")

ax.set_zlabel("PC3")

ax.set_title("3D PCA Projection")

plt.tight_layout()

plt.savefig(

    os.path.join(

        FIGURE_FOLDER,

        "pca_3d.png"

    )

)

plt.close()

print("PCA 3D completed.")

# ==========================================================================
# SAVE PCA DATASET
# ==========================================================================

pca_dataset = pd.concat(

    [

        df.reset_index(drop=True),

        pca3_df

    ],

    axis=1

)

pca_dataset.to_csv(

    os.path.join(

        CSV_FOLDER,

        "dataset_with_pca.csv"

    ),

    index=False

)

print("\nDataset with PCA saved.")

print("\nPart 2 Completed Successfully")

print("="*70)
# ==========================================================================
# PART 3
# K-MEANS CLUSTERING ANALYSIS
# ELBOW METHOD
# SILHOUETTE ANALYSIS
# ==========================================================================


print("\n" + "="*70)
print("PART 3 - K-MEANS CLUSTERING ANALYSIS")
print("="*70)


from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib


# ==========================================================================
# ELBOW METHOD
# ==========================================================================

print("\nRunning Elbow Method...")


inertia_values = []

k_range = range(2, 11)


for k in k_range:

    kmeans = KMeans(

        n_clusters=k,

        random_state=42,

        n_init=10

    )

    kmeans.fit(scaled_df)

    inertia_values.append(
        kmeans.inertia_
    )


elbow_df = pd.DataFrame({

    "Number of Clusters": list(k_range),

    "Inertia": inertia_values

})


elbow_df.to_csv(

    os.path.join(

        CSV_FOLDER,

        "elbow_method_results.csv"

    ),

    index=False

)



plt.figure(figsize=(8,5))


plt.plot(

    elbow_df["Number of Clusters"],

    elbow_df["Inertia"],

    marker="o"

)


plt.xlabel(
    "Number of Clusters (K)"
)

plt.ylabel(
    "Within Cluster Sum of Squares"
)


plt.title(
    "Elbow Method for Optimal K"
)


plt.grid(True)


plt.tight_layout()


plt.savefig(

    os.path.join(

        FIGURE_FOLDER,

        "elbow_method.png"

    )

)


plt.close()


print("Elbow Method Completed")



# ==========================================================================
# SILHOUETTE ANALYSIS
# ==========================================================================


print("\nCalculating Silhouette Scores...")


silhouette_values = []


for k in k_range:


    model = KMeans(

        n_clusters=k,

        random_state=42,

        n_init=10

    )


    labels = model.fit_predict(

        scaled_df

    )


    score = silhouette_score(

        scaled_df,

        labels

    )


    silhouette_values.append(score)



silhouette_df = pd.DataFrame({

    "Number of Clusters": list(k_range),

    "Silhouette Score": silhouette_values

})



silhouette_df.to_csv(

    os.path.join(

        CSV_FOLDER,

        "silhouette_scores.csv"

    ),

    index=False

)



best_k = silhouette_df.loc[

    silhouette_df["Silhouette Score"].idxmax(),

    "Number of Clusters"

]


print(
    "\nOptimal Number of Clusters :",
    best_k
)



plt.figure(figsize=(8,5))


plt.plot(

    silhouette_df["Number of Clusters"],

    silhouette_df["Silhouette Score"],

    marker="o"

)


plt.xlabel(
    "Number of Clusters"
)


plt.ylabel(
    "Silhouette Score"
)


plt.title(
    "Silhouette Analysis"
)


plt.grid(True)


plt.tight_layout()


plt.savefig(

    os.path.join(

        FIGURE_FOLDER,

        "silhouette_analysis.png"

    )

)


plt.close()



print("Silhouette Analysis Completed")



# ==========================================================================
# FINAL K-MEANS MODEL
# ==========================================================================


print("\nTraining Final K-Means Model...")


final_kmeans = KMeans(

    n_clusters=int(best_k),

    random_state=42,

    n_init=20

)



cluster_labels = final_kmeans.fit_predict(

    scaled_df

)

# Add final K-Means cluster labels
# Use lowercase 'cluster' consistently throughout the project.

clustered_dataset = df.copy()

# Remove any previous cluster columns
for old_col in ["Cluster", "cluster"]:
    if old_col in clustered_dataset.columns:
        clustered_dataset = clustered_dataset.drop(columns=[old_col])

# Add the FINAL K-Means labels
clustered_dataset["cluster"] = cluster_labels

print("\nFINAL K-MEANS CLUSTER DISTRIBUTION:")
print(
    clustered_dataset["cluster"]
    .value_counts()
    .sort_index()
)






clustered_dataset.to_csv(
    os.path.join(

        CSV_FOLDER,

        "kmeans_cluster_assignments.csv"

    ),

    index=False

)



print("Cluster Assignments Saved")



# ==========================================================================
# CLUSTER STATISTICS
# ==========================================================================


cluster_statistics = clustered_dataset.groupby(
    "cluster"
)[numeric_features].mean()



cluster_statistics.to_csv(

    os.path.join(

        CSV_FOLDER,

        "cluster_statistics.csv"

    )

)



print("Cluster Statistics Saved")



# ==========================================================================
# SAVE MODEL
# ==========================================================================


joblib.dump(

    final_kmeans,

    os.path.join(

        MODEL_FOLDER,

        "kmeans_model.pkl"

    )

)



print("K-Means Model Saved")



# ==========================================================================
# PCA CLUSTER VISUALISATION
# ==========================================================================


print("\nCreating PCA Cluster Visualisation...")


pca_cluster = PCA(

    n_components=2

)


pca_result = pca_cluster.fit_transform(

    scaled_df

)



plt.figure(figsize=(8,6))


plt.scatter(

    pca_result[:,0],

    pca_result[:,1],

    c=cluster_labels,

    s=40

)



plt.xlabel(
    "Principal Component 1"
)


plt.ylabel(
    "Principal Component 2"
)


plt.title(
    "K-Means Clusters Visualised Using PCA"
)


plt.grid(True)


plt.tight_layout()



plt.savefig(

    os.path.join(

        FIGURE_FOLDER,

        "kmeans_pca_clusters.png"

    )

)


plt.close()



print("PCA Cluster Visualisation Saved")



print("\nPart 3 Completed Successfully")

print("="*70)

# ==========================================================================
# PART 4
# CLUSTER INTERPRETATION
# ==========================================================================

print("\n" + "="*70)
print("PART 4 - CLUSTER INTERPRETATION")
print("="*70)

# Use the final K-Means dataset generated in Part 3
clustered_dataset = df.copy()

clustered_dataset["Cluster"] = cluster_labels

print("\nCluster distribution:")
print(
    clustered_dataset["Cluster"]
    .value_counts()
    .sort_index()
)

# ==========================================================================
# CLUSTER MEAN VALUES
# ==========================================================================

print("\nGenerating Cluster Mean Values...")

cluster_mean = (
    clustered_dataset
    .groupby("Cluster")[numeric_features]
    .mean()
)

cluster_mean.to_csv(
    os.path.join(
        CSV_FOLDER,
        "Table_4_1_Cluster_Mean_Values.csv"
    )
)

print("Cluster mean values saved.")

# ==========================================================================
# CLUSTER STANDARD DEVIATION
# ==========================================================================

print("\nGenerating Cluster Standard Deviations...")

cluster_std = (
    clustered_dataset
    .groupby("Cluster")[numeric_features]
    .std()
)

cluster_std.to_csv(
    os.path.join(
        CSV_FOLDER,
        "Table_4_2_Cluster_Standard_Deviation.csv"
    )
)

print("Cluster standard deviations saved.")

# ==========================================================================
# CLUSTER SIZE
# ==========================================================================

cluster_size = (
    clustered_dataset["Cluster"]
    .value_counts()
    .sort_index()
    .reset_index()
)

cluster_size.columns = [
    "Cluster",
    "Number_of_Samples"
]

cluster_size["Percentage"] = (
    cluster_size["Number_of_Samples"]
    / len(clustered_dataset)
    * 100
)

cluster_size.to_csv(
    os.path.join(
        CSV_FOLDER,
        "Table_4_4_Cluster_Size.csv"
    ),
    index=False
)

print("\nCluster sizes:")
print(cluster_size)

# ==========================================================================
# FINAL K-MEANS DATASET
# ==========================================================================

clustered_dataset.to_csv(
    os.path.join(
        CSV_FOLDER,
        "FINAL_CLUSTERED_GAIT_DATASET.csv"
    ),
    index=False
)

print("\nFinal clustered gait dataset saved.")

print("\nPart 4 Completed Successfully")
print("="*70)

# ==========================================================================
# PART 5
# ADVANCED CLUSTERING ALGORITHM COMPARISON
# HIERARCHICAL CLUSTERING
# DBSCAN
# GAUSSIAN MIXTURE MODEL
# ==========================================================================

print("\n" + "="*70)
print("PART 5 - ADVANCED CLUSTERING ALGORITHM COMPARISON")
print("="*70)

from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

# ==========================================================================
# 5.1 HIERARCHICAL CLUSTERING
# ==========================================================================

print("\nRunning Hierarchical Clustering...")

hierarchical_model = AgglomerativeClustering(
    n_clusters=best_k,
    linkage="ward"
)

hierarchical_labels = hierarchical_model.fit_predict(
    scaled_df
)

hier_silhouette = silhouette_score(
    scaled_df,
    hierarchical_labels
)

hier_db = davies_bouldin_score(
    scaled_df,
    hierarchical_labels
)

hier_ch = calinski_harabasz_score(
    scaled_df,
    hierarchical_labels
)

print("Hierarchical Clustering Completed")

print("Silhouette Score:", round(hier_silhouette, 4))
print("Davies-Bouldin Index:", round(hier_db, 4))
print("Calinski-Harabasz Index:", round(hier_ch, 4))

# ==========================================================================
# 5.2 DBSCAN
# ==========================================================================

print("\nRunning DBSCAN...")

dbscan_model = DBSCAN(
    eps=1.5,
    min_samples=5
)

dbscan_labels = dbscan_model.fit_predict(
    scaled_df
)

unique_dbscan = set(dbscan_labels)

db_valid = dbscan_labels != -1

if (
    len(unique_dbscan - {-1}) >= 2
    and db_valid.sum() > 10
):

    db_silhouette = silhouette_score(
        scaled_df[db_valid],
        dbscan_labels[db_valid]
    )

    db_db = davies_bouldin_score(
        scaled_df[db_valid],
        dbscan_labels[db_valid]
    )

    db_ch = calinski_harabasz_score(
        scaled_df[db_valid],
        dbscan_labels[db_valid]
    )

else:

    db_silhouette = -1
    db_db = -1
    db_ch = -1

print("DBSCAN Completed")

print(
    "DBSCAN Distribution:"
)

print(
    pd.Series(
        dbscan_labels,
        name="DBSCAN_Cluster"
    ).value_counts().sort_index()
)

print(
    "Silhouette Score:",
    round(db_silhouette, 4)
)

print(
    "Davies-Bouldin Index:",
    round(db_db, 4)
)

print(
    "Calinski-Harabasz Index:",
    round(db_ch, 4)
)

# ==========================================================================
# 5.3 GAUSSIAN MIXTURE MODEL
# ==========================================================================

print("\nRunning Gaussian Mixture Model...")

gmm_model = GaussianMixture(
    n_components=best_k,
    random_state=42,
    n_init=10
)

gmm_labels = gmm_model.fit_predict(
    scaled_df
)

gmm_silhouette = silhouette_score(
    scaled_df,
    gmm_labels
)

gmm_db = davies_bouldin_score(
    scaled_df,
    gmm_labels
)

gmm_ch = calinski_harabasz_score(
    scaled_df,
    gmm_labels
)

print("Gaussian Mixture Model Completed")

print(
    "Silhouette Score:",
    round(gmm_silhouette, 4)
)

print(
    "Davies-Bouldin Index:",
    round(gmm_db, 4)
)

print(
    "Calinski-Harabasz Index:",
    round(gmm_ch, 4)
)
# ==========================================================================
# 5.4 ALGORITHM COMPARISON
# ==========================================================================

print("\nCalculating final algorithm comparison metrics...")

# K-Means metrics
kmeans_silhouette = silhouette_score(
    scaled_df,
    cluster_labels
)

kmeans_db = davies_bouldin_score(
    scaled_df,
    cluster_labels
)

kmeans_ch = calinski_harabasz_score(
    scaled_df,
    cluster_labels
)

comparison_results = pd.DataFrame({

    "Algorithm": [
        "K-Means",
        "Hierarchical",
        "DBSCAN",
        "Gaussian Mixture Model"
    ],

    "Silhouette Score": [
        kmeans_silhouette,
        hier_silhouette,
        db_silhouette,
        gmm_silhouette
    ],

    "Davies-Bouldin Index": [
        kmeans_db,
        hier_db,
        db_db,
        gmm_db
    ],

    "Calinski-Harabasz Index": [
        kmeans_ch,
        hier_ch,
        db_ch,
        gmm_ch
    ]

})

# Save comparison table

comparison_path = os.path.join(
    CSV_FOLDER,
    "clustering_algorithm_comparison.csv"
)

comparison_results.to_csv(
    comparison_path,
    index=False
)

print("\nAlgorithm Comparison")
print(
    comparison_results.to_string(
        index=False
    )
)

# ==========================================================================
# 5.5 SELECT BEST ALGORITHM
# ==========================================================================

best_algorithm = comparison_results.loc[
    comparison_results["Silhouette Score"].idxmax(),
    "Algorithm"
]

print(
    "\nBest Clustering Algorithm:",
    best_algorithm
)

with open(
    os.path.join(
        REPORT_FOLDER,
        "best_clustering_algorithm.txt"
    ),
    "w",
    encoding="utf-8"
) as f:

    f.write(
        f"Best Clustering Algorithm: {best_algorithm}\n"
    )# ==========================================================================
# 5.5 SELECT BEST ALGORITHM
# ==========================================================================

# Higher Silhouette Score = better
best_algorithm = comparison_results.loc[
    comparison_results["Silhouette Score"].idxmax(),
    "Algorithm"
]

print(
    "\nBest Clustering Algorithm:",
    best_algorithm
)

with open(
    os.path.join(
        REPORT_FOLDER,
        "best_clustering_algorithm.txt"
    ),
    "w",
    encoding="utf-8"
) as f:

    f.write(
        f"Best Clustering Algorithm: {best_algorithm}\n"
    )

# ==========================================================================
# 5.6 SAVE ALL CLUSTER LABELS
# ==========================================================================

advanced_clusters = clustered_dataset.copy()

advanced_clusters["Hierarchical_Cluster"] = (
    hierarchical_labels
)

advanced_clusters["DBSCAN_Cluster"] = (
    dbscan_labels
)

advanced_clusters["GMM_Cluster"] = (
    gmm_labels
)

advanced_results_path = os.path.join(
    CSV_FOLDER,
    "advanced_clustering_results.csv"
)

advanced_clusters.to_csv(
    advanced_results_path,
    index=False
)

print(
    "\nAdvanced clustering results saved:"
)

print(
    advanced_results_path
)

# ==========================================================================
# 5.7 CLUSTER DISTRIBUTIONS
# ==========================================================================

print("\nK-Means Distribution:")
print(
    pd.Series(
        cluster_labels,
        name="KMeans_Cluster"
    ).value_counts().sort_index()
)

print("\nHierarchical Distribution:")
print(
    pd.Series(
        hierarchical_labels,
        name="Hierarchical_Cluster"
    ).value_counts().sort_index()
)

print("\nDBSCAN Distribution:")
print(
    pd.Series(
        dbscan_labels,
        name="DBSCAN_Cluster"
    ).value_counts().sort_index()
)

print("\nGMM Distribution:")
print(
    pd.Series(
        gmm_labels,
        name="GMM_Cluster"
    ).value_counts().sort_index()
)

# ==========================================================================
# 5.8 ALGORITHM COMPARISON FIGURE
# ==========================================================================

plt.figure(figsize=(10, 6))

plt.bar(
    comparison_results["Algorithm"],
    comparison_results["Silhouette Score"]
)

plt.xlabel(
    "Clustering Algorithm"
)

plt.ylabel(
    "Silhouette Score"
)

plt.title(
    "Comparison of Clustering Algorithms"
)

plt.xticks(
    rotation=30,
    ha="right"
)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_FOLDER,
        "algorithm_comparison.png"
    ),
    dpi=300
)

plt.close()

print(
    "\nAlgorithm comparison figure saved."
)

print("\nPart 5 Completed Successfully")
print("="*70)

# ==========================================================================
# PART 6
# FINAL CHAPTER 4 RESULTS GENERATION
# ==========================================================================
#
# This section:
# 1. Creates final cluster statistics
# 2. Creates cluster mean / STD tables
# 3. Creates cluster size table
# 4. Creates cluster profiles
# 5. Creates final PCA cluster map
# 6. Creates cluster distribution figure
# 7. Creates feature comparison figure
# 8. Saves the final clustered gait dataset
# 9. Creates a Chapter 4 summary text file
# ==========================================================================

print("\n" + "="*70)
print("PART 6 - FINAL CHAPTER 4 RESULTS GENERATION")
print("="*70)

# ==========================================================================
# 6.1 CREATE FINAL DATASET
# ==========================================================================

print("\nPreparing final clustered dataset...")

final_results = df.copy()

# IMPORTANT:
# Use the current successful 5-cluster K-Means result.
final_results["Cluster"] = cluster_labels

# Add advanced clustering labels
final_results["Hierarchical_Cluster"] = hierarchical_labels
final_results["DBSCAN_Cluster"] = dbscan_labels
final_results["GMM_Cluster"] = gmm_labels

print("\nFinal dataset shape:")
print(final_results.shape)

print("\nFinal dataset columns:")
print(final_results.columns.tolist())

# ==========================================================================
# 6.2 K-MEANS CLUSTER SIZE
# ==========================================================================

print("\nCalculating K-Means cluster sizes...")

cluster_size = (
    final_results["Cluster"]
    .value_counts()
    .sort_index()
    .reset_index()
)

cluster_size.columns = [
    "Cluster",
    "Number_of_Samples"
]

cluster_size["Percentage"] = (
    cluster_size["Number_of_Samples"]
    / len(final_results)
    * 100
)

cluster_size["Percentage"] = (
    cluster_size["Percentage"]
    .round(2)
)

cluster_size.to_csv(
    os.path.join(
        CSV_FOLDER,
        "Table_4_4_Cluster_Size.csv"
    ),
    index=False
)

print(cluster_size)

# ==========================================================================
# 6.3 CLUSTER MEAN VALUES
# ==========================================================================

print("\nCalculating cluster mean values...")

cluster_mean = (
    final_results
    .groupby("Cluster")[numeric_features]
    .mean()
    .round(4)
)

cluster_mean.to_csv(
    os.path.join(
        CSV_FOLDER,
        "Table_4_1_Cluster_Mean_Values.csv"
    )
)

print("Cluster mean table saved.")

# ==========================================================================
# 6.4 CLUSTER STANDARD DEVIATION
# ==========================================================================

print("\nCalculating cluster standard deviations...")

cluster_std = (
    final_results
    .groupby("Cluster")[numeric_features]
    .std()
    .round(4)
)

cluster_std.to_csv(
    os.path.join(
        CSV_FOLDER,
        "Table_4_2_Cluster_Standard_Deviation.csv"
    )
)

print("Cluster standard deviation table saved.")

# ==========================================================================
# 6.5 MEAN ± STANDARD DEVIATION TABLE
# ==========================================================================

print("\nCreating mean ± standard deviation table...")

cluster_mean_std = pd.DataFrame(
    index=cluster_mean.index
)

for feature in numeric_features:

    cluster_mean_std[feature] = (
        cluster_mean[feature].round(4).astype(str)
        + " ± "
        + cluster_std[feature].round(4).astype(str)
    )

cluster_mean_std.to_csv(
    os.path.join(
        CSV_FOLDER,
        "Table_4_3_Cluster_Mean_STD_Summary.csv"
    )
)

print("Mean ± standard deviation table saved.")

# ==========================================================================
# 6.6 CLUSTER FEATURE PROFILES
# ==========================================================================

print("\nGenerating cluster feature profiles...")

cluster_profile = cluster_mean.copy()

cluster_profile.to_csv(
    os.path.join(
        CSV_FOLDER,
        "cluster_feature_profiles.csv"
    )
)

# ==========================================================================
# 6.7 CLUSTER DISTRIBUTION FIGURE
# ==========================================================================

print("\nGenerating cluster distribution figure...")

plt.figure(figsize=(9, 6))

plt.bar(
    cluster_size["Cluster"].astype(str),
    cluster_size["Number_of_Samples"]
)

plt.xlabel(
    "K-Means Cluster"
)

plt.ylabel(
    "Number of Gait Samples"
)

plt.title(
    "Distribution of Gait Samples Across K-Means Clusters"
)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_FOLDER,
        "Figure_4_3_Cluster_Size_Distribution.png"
    ),
    dpi=300
)

plt.close()

print("Cluster distribution figure saved.")

# ==========================================================================
# 6.8 PCA CLUSTER MAP
# ==========================================================================

print("\nGenerating final PCA cluster map...")

pca_final = PCA(
    n_components=2
)

pca_final_result = pca_final.fit_transform(
    scaled_df
)

pca_final_df = pd.DataFrame({

    "PCA1": pca_final_result[:, 0],

    "PCA2": pca_final_result[:, 1],

    "Cluster": cluster_labels

})

pca_final_df.to_csv(
    os.path.join(
        CSV_FOLDER,
        "pca_2d.csv"
    ),
    index=False
)

plt.figure(figsize=(10, 7))

plt.scatter(
    pca_final_df["PCA1"],
    pca_final_df["PCA2"],
    c=pca_final_df["Cluster"],
    s=45
)

plt.xlabel(
    "Principal Component 1"
)

plt.ylabel(
    "Principal Component 2"
)

plt.title(
    "PCA-Based Visualisation of K-Means Gait Clusters"
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_FOLDER,
        "Figure_4_1_PCA_Cluster_Map.png"
    ),
    dpi=300
)

plt.close()

print("PCA cluster map saved.")

# ==========================================================================
# 6.9 CLUSTER FEATURE HEATMAP
# ==========================================================================

print("\nGenerating cluster feature heatmap...")

# Standardise cluster means only for visual comparison

heatmap_data = cluster_mean.copy()

heatmap_data = (
    heatmap_data - heatmap_data.mean()
) / heatmap_data.std()

plt.figure(figsize=(14, 7))

plt.imshow(
    heatmap_data,
    aspect="auto",
    interpolation="nearest",
    cmap="coolwarm"
)

plt.colorbar(
    label="Standardised Cluster Mean"
)

plt.xticks(
    range(len(heatmap_data.columns)),
    heatmap_data.columns,
    rotation=90,
    fontsize=8
)

plt.yticks(
    range(len(heatmap_data.index)),
    [
        f"Cluster {x}"
        for x in heatmap_data.index
    ]
)

plt.xlabel(
    "Gait Features"
)

plt.ylabel(
    "K-Means Cluster"
)

plt.title(
    "Cluster Feature Profile Heatmap"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_FOLDER,
        "Figure_4_2_Cluster_Feature_Heatmap.png"
    ),
    dpi=300
)

plt.close()

print("Cluster heatmap saved.")

# ==========================================================================
# 6.10 FINAL CLUSTERED DATASET
# ==========================================================================

print("\nSaving FINAL_CLUSTERED_GAIT_DATASET.csv...")

final_dataset_path = os.path.join(
    CSV_FOLDER,
    "FINAL_CLUSTERED_GAIT_DATASET.csv"
)

final_results.to_csv(
    final_dataset_path,
    index=False
)

print(
    "Final dataset saved:"
)

print(
    final_dataset_path
)

# ==========================================================================
# 6.11 CHAPTER 4 SUMMARY
# ==========================================================================

print("\nGenerating Chapter 4 summary...")

summary_path = os.path.join(
    REPORT_FOLDER,
    "Chapter4_Clustering_Summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "CHAPTER 4 - CLUSTERING ANALYSIS SUMMARY\n"
    )

    f.write(
        "=" * 60 + "\n\n"
    )

    f.write(
        f"Total gait samples: {len(final_results)}\n"
    )

    f.write(
        f"Number of K-Means clusters: {best_k}\n\n"
    )

    f.write(
        "K-MEANS CLUSTER DISTRIBUTION\n"
    )

    f.write(
        "-" * 40 + "\n"
    )

    for _, row in cluster_size.iterrows():

        f.write(
            f"Cluster {int(row['Cluster'])}: "
            f"{int(row['Number_of_Samples'])} samples "
            f"({row['Percentage']:.2f}%)\n"
        )

    f.write("\n")

    f.write(
        "CLUSTERING ALGORITHM COMPARISON\n"
    )

    f.write(
        "-" * 40 + "\n"
    )

    f.write(
        comparison_results.to_string(
            index=False
        )
    )

    f.write("\n\n")

    f.write(
        f"Best algorithm based on silhouette score: "
        f"{best_algorithm}\n"
    )

    f.write("\n")

    f.write(
        "The clustering analysis identified distinct "
        "patterns within the gait dataset based on "
        "kinematic, spatial and centre-of-mass features.\n"
    )

print(
    "Chapter 4 summary saved."
)

# ==========================================================================
# 6.12 FINAL VALIDATION
# ==========================================================================

print("\n" + "="*70)
print("FINAL CHAPTER 4 VALIDATION")
print("="*70)

print(
    "\nFinal dataset shape:",
    final_results.shape
)

print(
    "\nMissing values:",
    final_results.isna().sum().sum()
)

print(
    "\nDuplicate rows:",
    final_results.duplicated().sum()
)

print(
    "\nK-Means cluster distribution:"
)

print(
    final_results["Cluster"]
    .value_counts()
    .sort_index()
)

print(
    "\nAdvanced clustering columns:"
)

print(
    [
        "Cluster",
        "Hierarchical_Cluster",
        "DBSCAN_Cluster",
        "GMM_Cluster"
    ]
)

print("\n" + "="*70)
print("PART 6 COMPLETED SUCCESSFULLY")
print("="*70)

print("\nCHAPTER 4 CLUSTERING ANALYSIS COMPLETE")
print("="*70)