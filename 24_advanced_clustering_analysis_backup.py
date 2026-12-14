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


scaler = StandardScaler()

scaled_df = scaler.fit_transform(
    feature_df
)

scaled_df = pd.DataFrame(
    scaled_df,
    columns=feature_df.columns
)


scaled_df.to_csv(

    os.path.join(

        CSV_FOLDER,

        "scaled_features.csv"

    ),

    index=False

)


print("Feature Scaling Completed")

# ==========================================================================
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






df_clustered.to_csv(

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



cluster_summary.to_csv(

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
