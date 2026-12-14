import pandas as pd
import matplotlib.pyplot as plt
import os


# ==========================
# PATHS
# ==========================

BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUTPUT_FOLDER = os.path.join(
    BASE_PATH,
    "output"
)


# ==========================
# READ CSV FILES
# ==========================

temporal_file = os.path.join(
    OUTPUT_FOLDER,
    "gait_parameters.csv"
)


spatial_file = os.path.join(
    OUTPUT_FOLDER,
    "spatial_gait_parameters.csv"
)


temporal = pd.read_csv(
    temporal_file
)


spatial = pd.read_csv(
    spatial_file
)



print(temporal)
print(spatial)



# ==========================
# TEMPORAL PARAMETERS PLOT
# ==========================


plt.figure(figsize=(10,6))


plt.bar(
    temporal["Parameter"],
    temporal["Value"]
)


plt.xticks(
    rotation=45,
    ha="right"
)


plt.ylabel(
    "Value"
)


plt.title(
    "Temporal Gait Parameters"
)


plt.tight_layout()


plt.savefig(
    os.path.join(
        OUTPUT_FOLDER,
        "temporal_gait_parameters.png"
    ),
    dpi=300
)


plt.show()



# ==========================
# SPATIAL PARAMETERS PLOT
# ==========================


plt.figure(figsize=(10,6))


plt.bar(
    spatial["Parameter"],
    spatial["Value"]
)


plt.xticks(
    rotation=45,
    ha="right"
)


plt.ylabel(
    "Value (pixels)"
)


plt.title(
    "Spatial Gait Parameters"
)


plt.tight_layout()


plt.savefig(
    os.path.join(
        OUTPUT_FOLDER,
        "spatial_gait_parameters.png"
    ),
    dpi=300
)


plt.show()



# ==========================
# KNEE ANGLE VARIATION
# ==========================


gait_file = os.path.join(
    OUTPUT_FOLDER,
    "gait_data.csv"
)


df = pd.read_csv(
    gait_file
)



plt.figure(figsize=(12,5))


plt.plot(
    df["time"],
    df["left_knee_angle"],
    label="Left Knee"
)


plt.plot(
    df["time"],
    df["right_knee_angle"],
    label="Right Knee"
)


plt.xlabel(
    "Time (seconds)"
)


plt.ylabel(
    "Knee Angle (degrees)"
)


plt.title(
    "Knee Joint Angle Variation During Walking"
)


plt.legend()


plt.grid()


plt.tight_layout()


plt.savefig(
    os.path.join(
        OUTPUT_FOLDER,
        "knee_angle_curve.png"
    ),
    dpi=300
)


plt.show()



print("======================")
print("PLOTS GENERATED")
print("======================")

print(
    "Saved in:",
    OUTPUT_FOLDER
)