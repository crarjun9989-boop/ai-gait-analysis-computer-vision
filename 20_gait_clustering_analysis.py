# ============================================================
# CHAPTER 4 - GAIT CLUSTERING ANALYSIS
# ============================================================

import os
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"C:\Users\vicky\Gait_Analysis_Project"


INPUT_FILE = os.path.join(
    BASE_DIR,
    "output",
    "chapter4_results",
    "chapter4_feature_dataset.csv"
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
# LOAD DATASET
# ============================================================


print("\n")
print("="*60)
print("CHAPTER 4 GAIT CLUSTERING ANALYSIS")
print("="*60)



print("\nLoading dataset...")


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
# KEEP VIDEO INFORMATION
# ============================================================


video_information = data[
    [
        "video_id"
    ]
].copy()



# ============================================================
# SELECT NUMERICAL FEATURES
# ============================================================


features = data.drop(
    columns=[
        "video_id"
    ]
)



# Remove non numerical columns if present

features = features.select_dtypes(
    include=[
        np.number
    ]
)


print(
    "\nNumerical features:"
)


print(
    features.columns.tolist()
)
# ============================================================
# HANDLE MISSING VALUES
# ============================================================


print("\nHandling missing values...")


features = features.interpolate(
    limit_direction="both"
)


features = features.bfill()

features = features.ffill()



# ============================================================
# FEATURE SCALING
# ============================================================


print("\nScaling features...")


scaler = StandardScaler()


scaled_features = scaler.fit_transform(
    features
)



print(
    "Scaling completed"
)



# ============================================================
# ELBOW METHOD
# ============================================================


print("\nFinding optimal number of clusters...")


inertia = []


cluster_range = range(
    2,
    11
)


for k in cluster_range:


    kmeans = KMeans(

        n_clusters=k,

        random_state=42,

        n_init=10

    )


    kmeans.fit(
        scaled_features
    )


    inertia.append(
        kmeans.inertia_
    )



# Plot elbow curve


plt.figure(
    figsize=(8,5)
)


plt.plot(

    list(cluster_range),

    inertia,

    marker="o"

)


plt.xlabel(
    "Number of clusters (K)"
)


plt.ylabel(
    "Within Cluster Sum of Squares"
)


plt.title(
    "Elbow Method for Gait Clustering"
)


plt.grid()



elbow_path = os.path.join(

    FIGURE_DIR,

    "elbow_curve.png"

)


plt.savefig(
    elbow_path,
    dpi=300,
    bbox_inches="tight"
)


plt.close()



print(
    "Saved:",
    elbow_path
)



# ============================================================
# SILHOUETTE SCORE
# ============================================================


silhouette_results = []



for k in cluster_range:


    model = KMeans(

        n_clusters=k,

        random_state=42,

        n_init=10

    )


    labels = model.fit_predict(
        scaled_features
    )


    score = silhouette_score(

        scaled_features,

        labels

    )


    silhouette_results.append(

        {

            "clusters": k,

            "silhouette_score": score

        }

    )



silhouette_df = pd.DataFrame(
    silhouette_results
)



print("\nSilhouette scores:")

print(
    silhouette_df
)



silhouette_file = os.path.join(

    OUTPUT_DIR,

    "silhouette_scores.csv"

)


silhouette_df.to_csv(

    silhouette_file,

    index=False

)


print(

    "Saved:",

    silhouette_file

)
# ============================================================
# FINAL K-MEANS CLUSTERING
# ============================================================


print("\nRunning final K-Means clustering...")


# Choose number of clusters
# You can change after checking silhouette score

BEST_K = 3



kmeans = KMeans(

    n_clusters=BEST_K,

    random_state=42,

    n_init=10

)



cluster_labels = kmeans.fit_predict(
    scaled_features
)



print(
    "Clusters created:",
    BEST_K
)



# ============================================================
# ADD CLUSTER LABELS
# ============================================================


clustered_data = video_information.copy()



clustered_data["cluster"] = (
    cluster_labels
)



# Add original features

for column in features.columns:

    clustered_data[column] = (
        features[column].values
    )



# Save clustering dataset


cluster_file = os.path.join(

    OUTPUT_DIR,

    "gait_clusters.csv"

)


clustered_data.to_csv(

    cluster_file,

    index=False

)



print(

    "Saved:",

    cluster_file

)



# ============================================================
# PCA DIMENSIONALITY REDUCTION
# ============================================================


print("\nRunning PCA...")


pca = PCA(
    n_components=2
)


pca_result = pca.fit_transform(
    scaled_features
)



pca_df = pd.DataFrame(

    {

        "PCA1": pca_result[:,0],

        "PCA2": pca_result[:,1],

        "cluster": cluster_labels

    }

)



# Save PCA values


pca_file = os.path.join(

    OUTPUT_DIR,

    "pca_cluster_results.csv"

)



pca_df.to_csv(

    pca_file,

    index=False

)



print(

    "Saved:",

    pca_file

)



# ============================================================
# PCA CLUSTER VISUALIZATION
# ============================================================


plt.figure(
    figsize=(8,6)
)



plt.scatter(

    pca_df["PCA1"],

    pca_df["PCA2"],

    c=pca_df["cluster"]

)



plt.xlabel(
    "Principal Component 1"
)


plt.ylabel(
    "Principal Component 2"
)


plt.title(
    "PCA Visualization of Gait Clusters"
)


plt.grid()



pca_plot = os.path.join(

    FIGURE_DIR,

    "pca_clusters.png"

)



plt.savefig(

    pca_plot,

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(

    "Saved:",

    pca_plot

)



# ============================================================
# CLUSTER SUMMARY
# ============================================================


cluster_summary = clustered_data.groupby(
    "cluster"
).mean(
    numeric_only=True
)



summary_file = os.path.join(

    OUTPUT_DIR,

    "cluster_summary.csv"

)



cluster_summary.to_csv(

    summary_file

)



print(

    "Saved:",

    summary_file

)



# ============================================================
# COMPLETION
# ============================================================


print("\n")
print("="*60)
print("CHAPTER 4 CLUSTERING COMPLETE")
print("="*60)


print(
    "Total samples:",
    len(clustered_data)
)


print(
    "Number of clusters:",
    BEST_K
)


print("\nOutputs:")
print(cluster_file)
print(pca_file)
print(pca_plot)
print(summary_file)


print("\nDONE")